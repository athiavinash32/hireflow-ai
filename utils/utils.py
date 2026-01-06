import logging
import re
from typing import Any, List
from langchain.schema import Document


def get_logger(name: str) -> logging.Logger:
    """Create standardized logger with timestamp formatting"""
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s"
    )
    return logging.getLogger(name)


def clean_text(text: str) -> str:
    """Normalize text by removing extra whitespace and invalid characters"""
    if not text:
        return ""

    # Normalize whitespace (multiple spaces/tabs/newlines to single space)
    text = re.sub(r"\s+", " ", text)
    # Keep only alphanumeric, common punctuation, and symbols
    text = re.sub(r"[^\w\s\.\,\-\+\@\#\&\*\(\)]", "", text)
    return text.strip()


def is_quota_error(error: Exception) -> bool:
    """Detect API quota/rate limit errors for graceful handling"""
    error_str = str(error).lower()
    return "429" in str(error) or "quota" in error_str or "rate limit" in error_str


def get_doc_ids(documents: List[Document]):
    """
    Return candidate IDs (preserves order).
    Falls back to 'doc_{index}' if 'candidate_id' is missing.
    """

    ids = []
    for i, doc in enumerate(documents):
        doc_id = doc.metadata["candidate_id"]
        if doc_id is not None:
            ids.append(doc_id)
        else:
            ids.append(f"doc_{i}")
    return ids


def log_section(logger, title: str, char: str = "=", width: int = 80):
    logger.info(char * width)
    logger.info(f"{title}".center(width))
    logger.info(char * width)


def format_reranked_results(results: list[dict]) -> str:
    formatted = []

    for idx, r in enumerate(results, start=1):
        meta = r["metadata"]

        formatted.append(
            {
                "rank": idx,
                "candidate_id": meta.get("candidate_id"),
                "final_score": r["final_score"],
                "base_score": r["base_score"],
                "name": meta.get("name"),
                "role": meta.get("role"),
                "experience": meta.get("experience"),
                "skills": meta.get("skills", []),
                "location": meta.get("location"),
                "source": meta.get("source"),
                "role_noramlized": meta.get("role_normalized"),
                "domain_normalized": meta.get("domain_normalized"),
                "seniority": meta.get("seniority"),
                "current_company": meta.get("current_company")

                # "page_content": r["page_content"]
            }
        )

    return formatted

def build_jd_context(jd: dict[str,Any]) -> str:
    responsibilities = "\n".join(jd["responsibilities"])
    skills = ", ".join(jd["skills"])

    jd_context = f"""
Role: {jd["role"]}
Location: {jd["location"]}
Experience Required: {jd["location"]}
Skills: {skills}
Responsibilities: 
{responsibilities}
Description: {jd["text"]}
Employment Type: {jd["employment_type"]}
"""
    return jd_context