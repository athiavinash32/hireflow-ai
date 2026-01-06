from pathlib import Path
import logging
from pprint import pformat
from utils.utils import log_section, format_reranked_results
from typing import Dict, Any, List
from langchain.schema import Document

from core.ingestion import DocumentProcessor
from core.parser import ResumeParser
from core.vector_store import VectorStore
from core.generation import RetrievalAnswerGenerator

logger = logging.getLogger(__name__)

def process_resume_file(
    dp: DocumentProcessor, rp: ResumeParser, file_path: Path
) -> Dict[str, Any]:
    logger.info(f"Processing {file_path}")
    text = dp.load_pdf(str(file_path))

    if not text:
        logger.warning(f"No text extracted from {file_path}")
        return

    parsed = rp.parse_resume(text, candidate_id=f"c_{file_path.stem}")
    if not parsed["success"]:
        logger.warning(f"Skipping {file_path.name}: {parsed['error']}")
        return None

    logger.info(f"LLM Parsing for {file_path.name} completed succesfully")
    return parsed["data"]


def process_resume_all(dp: DocumentProcessor, rp: ResumeParser, resumes_dir: Path, project_root: Path):
    if not resumes_dir.exists():
        logger.error(f"Resumes dir does not exist: {resumes_dir}")
        return

    resumes = []
    for p in resumes_dir.glob("*.pdf"):
        if p is None:
            continue  # skipped

        res_dict = process_resume_file(dp, rp, p)

        if res_dict is None:
            continue  # skipped resume

        res_dict["source"] = str(p.relative_to(project_root))
        resumes.append(res_dict)

    return resumes


def upsert_single_resume(vs: VectorStore, parsed: Dict[str, Any], file_path, original_filename = None):
    """Add resume specified at path"""
    filename = Path(original_filename).stem if original_filename else file_path.stem
    resume_doc = Document(
        page_content=parsed["text"],
        metadata={
            # identity
            "candidate_id": parsed["candidate_id"],
            "name": parsed.get("name"),
            "email": parsed.get("email", "").lower() or "NA",
            "phone": parsed.get("phone") or "NA",
            "location": parsed.get("location") or "NA",

            # professional snapshot
            "role": parsed.get("role") or "NA",
            "current_company": parsed.get("current_company") or "NA",
            "experience": (
                parsed.get("experience") if parsed.get("experience") is not None else -1
            ),
            "skills": parsed.get("skills", []),

            # "experience_history": parsed.get("experience_history", []), # these will give list of dictionaries which pinecone will not accept
            # "education": parsed.get("education", []),

            # normalized / filterable fields (already computed in parser.py)
            "role_normalized": parsed.get("role_normalized") or "NA",
            "domain_normalized": parsed.get("domain_normalized") or "NA",
            "seniority": parsed.get("seniority") or "NA",
            # traceability
            "filename": filename,
            "source": original_filename or str(file_path),
        },
    )

    if vs.is_ready():
        vs.add_resumes([resume_doc])
        logger.info(f"Sucessfully upserted {file_path.stem} to Vector DB")


def upsert_batch_resumes(vs: VectorStore, parsed_resumes: List[Dict[str, Any]]):
    """Add all resumes present in data/resume directory"""
    resume_documents = []
    for resume in parsed_resumes:
        try:
            resume_doc = Document(
                page_content=resume["text"],
                metadata={
                    # identity
                    "candidate_id": resume["candidate_id"],
                    "name": resume.get("name"),
                    "email": resume.get("email", "").lower() or "NA",
                    "phone": resume.get("phone") or "NA",
                    "location": resume.get("location") or "NA",
                    # professional snapshot
                    "role": resume.get("role") or "NA",
                    "current_company": resume.get("current_company") or "NA",
                    "experience": (
                        resume.get("experience")
                        if resume.get("experience") is not None
                        else -1
                    ),
                    "skills": resume.get("skills", []),
                    # "experience_history": resume.get("experience_history", []), # these will give list of dictionaries which pinecone will not accept
                    # "education": resume.get("education", []),
                    # normalized / filterable fields (already computed in parser.py)
                    "role_normalized": resume.get("role_normalized") or "NA",
                    "domain_normalized": resume.get("domain_normalized") or "NA",
                    "seniority": resume.get("seniority") or "NA",
                    # traceability
                    "filename": str(Path(resume["source"]).stem) or "NA",
                    "source": resume["source"],
                },
            )

            resume_documents.append(resume_doc)

        except Exception as e:
            logger.warning(f"Failed to process resume {resume.get('source')}: {e}")

    if vs.is_ready():
        vs.add_resumes(resume_documents)
        logger.info(f"Sucessfully upserted {len(resume_documents)} to Vector DB")


def process_jd(dp: DocumentProcessor, file_path: Path) -> Dict[str, Any]:
    logger.info(f"Processing {file_path}")
    jd_dict = dp.load_json(file_path)

    # logger.info(f"Job Description : \n{json.dumps(jd_dict, indent=4)}")

    return jd_dict


def search_and_summarize_resumes(
    vs: VectorStore, ag: RetrievalAnswerGenerator, jd_dict: Dict[str, Any]
):
    """Query vector DB for relevant chunks, send to LLM, return drafted answer."""

    if not vs.is_ready():
        logger.warning("Vectorstore is not ready.")
        return

    reranked_results = vs.search_resumes(jd_dict)  # k = 10

    formatted_data = format_reranked_results(reranked_results)
    
    log_section(logger, "RERANKED CANDIDATES")
    logger.info(
        "Reranked candidates:\n%s",
        pformat(
            [
                {"rank": item["rank"], "c_id": item["candidate_id"]}
                for item in formatted_data
            ],
            width=120,
            sort_dicts=False,
        ),
    )

    llm_output = ag.generate(job_description=jd_dict, candidates=formatted_data)

    return llm_output