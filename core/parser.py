from typing import Dict, Any

from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import AzureChatOpenAI

from utils.config import GOOGLE_API_KEY, LLM_MODEL, AZURE_OPENAI_KEY
from utils.schemas import Resume, JobDescription
from utils.utils import clean_text, is_quota_error
from utils.normalizer import normalize_role, infer_domain, infer_seniority

import time
import random
import logging
import json

logger = logging.getLogger(__name__)


class ResumeParser:
    """Uses LLM to extract structured data from resume text"""

    def __init__(self):
        """Set up LLM, output parser, and prompt template"""
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for LangChain parsing")

        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0.1
        )

        self.output_parser = PydanticOutputParser(pydantic_object=Resume)

        self.prompt_template = PromptTemplate(
            template="""

You are an expert resume parser.

Extract structured information from the resume text below.

Resume Text:
{resume_text}

Instructions:
- Extract information strictly according to the schema.
- Do not add, remove, or rename fields.
- Do not guess or fabricate values.
- If a field is missing, return null or an empty list as defined.
- Output must be valid JSON only.

{format_instructions}
""",
            input_variables=["resume_text"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )

    def parse_resume(
        self,
        text: str,
        candidate_id: str,
        max_retries: int = 5,
        base_delay: float = 1.0,  # seconds
        max_delay: float = 60.0,
    ) -> Dict[str, Any]:
        """
        Extract structured resume data with retry + exponential backoff
        to handle LLM quota / rate-limit issues safely.
        """

        try:
            cleaned_text = clean_text(text)
            chain = self.prompt_template | self.llm | self.output_parser

            for attempt in range(1, max_retries + 1):
                try:
                    parsed_resume = chain.invoke({"resume_text": cleaned_text})

                    parsed = parsed_resume.model_dump()
                    parsed["candidate_id"] = candidate_id

                    # Normalize deterministically
                    parsed["role_normalized"] = normalize_role(parsed.get("role"))
                    parsed["domain_normalized"] = infer_domain(parsed["role_normalized"])
                    parsed["seniority"] = infer_seniority(
                        parsed.get("role"),
                        parsed.get("experience")
                    )

                    # print(f"parsed : \n{json.dumps(parsed, indent=4)}")

                    # success -> exit immediately
                    return {
                        "success": True,
                        "data": parsed,
                        "candidate_id": candidate_id,
                        "error": None,
                    }

                except Exception as e:
                    # Retry ONLY for quota / rate-limit errors
                    if is_quota_error(e):
                        if attempt == max_retries:
                            logger.error(
                                f"Quota exceeded after {max_retries} retries. "
                                f"Candidate {candidate_id} skipped"
                            )
                            return {
                                "success": False,
                                "data": None,
                                "candidate_id": candidate_id,
                                "error": "Quota Exceeded",
                            }

                        # Exponential backoff with jitter
                        delay = min(base_delay * (attempt - 1), max_delay)
                        jitter = random.uniform(0, delay * 0.1)
                        sleep_time = delay + jitter

                        logger.warning(
                            f"Quota exceeded. Retrying in {sleep_time: .2f}s "
                            f"(attempt {attempt}/{max_retries})"
                        )
                        time.sleep(sleep_time)

                    else:
                        # Not retriable error -> fail fast
                        logger.error(f"Failed to parse resume {candidate_id}: {e}")
                        return {
                            "success": False,
                            "data": None,
                            "candidate_id": candidate_id,
                            "error": "Parse Failed",
                        }

        except Exception as e:
            logger.error(f"Failed to parse resumes: {e}")
