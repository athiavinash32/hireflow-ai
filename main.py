import argparse
from pathlib import Path
import sys

from pprint import pformat
from utils.utils import get_logger, log_section

# ensure project root is on path for imports
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from core.ingestion import DocumentProcessor
from core.parser import ResumeParser
from core.vector_store import VectorStore
from core.generation import RetrievalAnswerGenerator
from pipeline import (
    process_resume_file,
    process_resume_all,
    upsert_single_resume,
    upsert_batch_resumes,
    process_jd,
    search_and_summarize_resumes,
)

logger = get_logger("main")


def main():
    parser = argparse.ArgumentParser(
        description="Run ingestion + resume parser locally"
    )
    parser.add_argument("--file", "-f", type=str, help="Path to a single PDF resume")
    parser.add_argument(
        "--all", action="store_true", help="Process all PDFs in data/resumes"
    )
    parser.add_argument("--search", "-s", help="Path to job description json file")
    args = parser.parse_args()

    dp = DocumentProcessor()
    rp = ResumeParser()
    vs = VectorStore()
    ag = RetrievalAnswerGenerator()

    vs.initialize()

    if args.file:
        parsed_resume = process_resume_file(dp, rp, Path(args.file))

        if parsed_resume is not None:
            upsert_single_resume(vs, parsed_resume, Path(args.file))
        else:
            logger.info("Resume parsing failed or skipped")

    elif args.all:
        data_resumes_dir = project_root / "data" / "resumes"
        parsed_resumes = process_resume_all(dp, rp, data_resumes_dir, project_root)
        upsert_batch_resumes(vs, parsed_resumes)

    elif args.search:
        jd_dict = process_jd(dp, Path(args.search))

        if not jd_dict:
            logger.error("Error occured reading JSON.")
            return

        llm_output = search_and_summarize_resumes(vs, ag, jd_dict)

        if not llm_output["success"]:
            logger.error(llm_output["error"])
            return
        
        log_section(logger, "LLM OUTPUT")
        logger.info("llm output:\n%s", pformat(llm_output, width=120, sort_dicts=False))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
