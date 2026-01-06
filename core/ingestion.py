"""
Document loading and processing for resumes and job descriptions.
Converts PDF files to LangChain Document objects with metadata.
"""

from pathlib import Path
import json
from langchain_community.document_loaders import PyPDFLoader

from utils.utils import get_logger

logger = get_logger(__name__)


class DocumentProcessor:

    def load_pdf(self, file_path: str):
        try:

            loader = PyPDFLoader(file_path)
            documents = loader.load()

            if not documents:
                return ""

            full_text = "\n".join([doc.page_content for doc in documents])

            logger.info("Document processing completed sucessfully")
            return full_text.strip()

        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            return ""

    def load_json(self, file_path):
        try:
            if not file_path.exists():
                raise FileNotFoundError(f"File not found")
            
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
            
        except Exception as e:
            logger.error(f"Error loading JSON {file_path}: {e}")
            return ""
