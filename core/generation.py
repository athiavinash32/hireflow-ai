from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import AzureChatOpenAI
from langchain_core.exceptions import OutputParserException

from utils.config import GOOGLE_API_KEY, LLM_MODEL, AZURE_OPENAI_KEY
from utils.schemas import CandidateEvaluation, GenerationResult
from utils.utils import clean_text, is_quota_error, build_jd_context

from typing import Dict, List, Any
import time
import random
import logging
import json

logger = logging.getLogger(__name__)


class RetrievalAnswerGenerator:
    def __init__(self):
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not found.")

        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0.1
        )

        self.output_parser = PydanticOutputParser(pydantic_object=GenerationResult)

        self.prompt = PromptTemplate(
            template="""
You are a senior technical recruiter evaluating candidates for a specific role.

Job Description:
{job_description}

Evaluate each candidate strictly using the rules below.

Evaluation Rules (MANDATORY):
- Use ONLY the provided candidate data
- Do NOT infer or assume missing skills, experience, or tools
- Compare candidates ONLY against the job description requirements
- Consider role match, required skills coverage, experience relevance, and seniority
- Additional skills NOT mentioned in the job description should NOT increase the match score
- If any required skill is missing OR experience is just at the minimum threshold, gaps MUST be listed
- Candidates with significantly higher experience or stronger alignment should score higher than borderline matches
- Match score must be an integer between 0 and 100
- Avoid giving identical scores unless candidates are truly equivalent

Ranking Rules (MANDATORY):
- Rank 1 MUST have the highest match_score
- Match scores MUST be strictly non-increasing as rank increases
- If a candidate has a higher match_score, they MUST be ranked higher

Candidate Summary Rules:
- Add a concise 1-2 line summary per candidate
- Summary must reflect role fit, experience level, and overall suitability
- Do NOT introduce new information beyond the provided data

Candidates:
{candidates}

Output Rules:
- Return valid JSON only
- Follow the exact schema provided
- Do NOT include explanations outside JSON

{format_instructions}
""",
            input_variables=["job_description", "candidates"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )

    def _build_candidate_context(
        self, candidates: List[Dict[str, Any]], top_k: int = 5
    ) -> str:
        blocks = []

        for c in candidates[:top_k]:
            block = f"""
Rank: {c["rank"]}
Candidate ID: {c["candidate_id"]}
Name: {c["name"]}
Role: {c["role"]}
Experience: {c["experience"]}
Skills: {c["skills"]}
Domain: {c["domain_normalized"]}
Seniority: {c["seniority"]}
Location: {c["location"]}
Current Company: {c["current_company"]}
"""
            blocks.append(block)

        return "\n".join(blocks)

    def generate(
        self,
        job_description: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        max_retries: int = 5,
        base_delay: float = 1.0,  # seconds
    ):
        if not candidates:
            logger.warning("No Candidates passed to generator")
            return {"job_id": job_description["job_id"], "candidates": []}

        jd_context = build_jd_context(job_description)
        candidate_context = self._build_candidate_context(candidates, top_k)

        chain = self.prompt | self.llm | self.output_parser

        for attempt in range(max_retries):
            try:
                result = chain.invoke(
                    {
                        "job_description": jd_context,
                        "candidates": candidate_context,
                    }
                )

                data = result.model_dump()
                data.update({"success": True, "error": ""})

                return data

            except (OutputParserException, Exception) as e:
                logger.warning(f"LLM attempt {attempt+1}/{max_retries} failed: {e}")

                if attempt == max_retries - 1:
                    return {
                        "success": False,
                        "job_id": job_description.get("job_id", "unknown"),
                        "candidates": [],
                        "error": "LLM failed after retries",
                    }

                # Exponential backoff with jitter
                delay = max(base_delay * (attempt + 1), 0)
                jitter = random.uniform(0, delay * 0.1)
                sleep_time = delay + jitter

                logger.warning(
                    f"Unexpected error occured. Retrying in {sleep_time: .2f}s"
                    f"(attempt {attempt}/{max_retries})"
                )
                time.sleep(sleep_time)
