import time
from typing import Dict, Any, List
from langchain.schema import Document
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from utils.embeddings import get_embeddings
from utils.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_DIMENSION,
    PINECONE_METRIC,
)
from utils.utils import (
    get_logger,
    get_doc_ids,
    log_section,
    format_reranked_results,
)
from utils.normalizer import normalize_role, infer_seniority

logger = get_logger(__name__)


class VectorStore:
    """Manages Pinecone vector database for similarity document search"""

    def __init__(self):
        """Initialize Pinecone client and components"""
        self.pc_client = None  # Pinecone client instance
        self.vector_store = None  # lanchain's pincone vector client
        self._ready = False  # Ready status flag

    def initialize(self) -> bool:
        """Set up Pinecone client, index, and embedding model"""
        try:
            if not PINECONE_API_KEY:
                logger.warning("PINECONE_API_KEY is not set")
                return False

            # Create Pinecone client first
            self.pc_client = Pinecone(api_key=PINECONE_API_KEY)
            logger.info("Pinecone client created successfully")

            # Ensure index exists
            if not self.ensure_index():
                logger.error("Failed to ensure index exists")
                return False

            # Get embeddings
            embeddings_model = get_embeddings()
            if not embeddings_model:
                logger.error("Failed to get embeddings")
                return False

            # Get the index
            index = self.pc_client.Index(PINECONE_INDEX_NAME)

            # initializing vector_store
            self.vector_store = PineconeVectorStore(
                index=index, embedding=embeddings_model
            )
            logger.info("Vector store initialization completed successfully")

            self._ready = True
            return True

        except Exception as e:
            logger.error(f"Vector store initialization failed: {e}")
            self._ready = False
            return False

    def ensure_index(self) -> bool:
        """Create Pinecone index if it doesn't exist or recreate if dimension mismatch"""
        try:
            if not self.pc_client:
                logger.error("Pinecone client not initialized")
                return False

            # Check if index exists
            if PINECONE_INDEX_NAME in self.pc_client.list_indexes().names():
                index_info = self.pc_client.describe_index(PINECONE_INDEX_NAME)
                current_dim = index_info.dimension

                if current_dim == PINECONE_DIMENSION:
                    logger.info(
                        f"Index {PINECONE_INDEX_NAME} already exists with correct dimensions"
                    )
                    return True
                else:
                    logger.warning(
                        f"Index dimension mismatch: {current_dim} vs {PINECONE_DIMENSION}"
                    )
                    # Delete and recreate
                    self.pc_client.delete_index(PINECONE_INDEX_NAME)
                    logger.info(
                        f"Deleted index {PINECONE_INDEX_NAME} due to dimension mismatch"
                    )
                    time.sleep(5)  # Wait for deletion
            else:
                logger.info(f"Index {PINECONE_INDEX_NAME} not found, creating new one")

            # create new index
            spec = ServerlessSpec(cloud="aws", region="us-east-1")
            self.pc_client.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=PINECONE_DIMENSION,
                metric=PINECONE_METRIC,
                spec=spec,
            )
            logger.info(f"Created new index {PINECONE_INDEX_NAME}")
            # wait for index to be ready
            time.sleep(10)

            return True

        except Exception as e:
            logger.error(f"Failed to ensure index: {e}")
            return False

    def is_ready(self):
        """Check if all components are initialized and ready for use"""
        return self._ready

    def add_resumes(self, documents: List[Document]) -> bool:
        """Convert resume documents to embeddings and store in Pinecone"""

        try:
            if not self.is_ready():
                logger.error("Vector Store is not ready")
                return False

            # Getting the document ids
            doc_ids = get_doc_ids(documents)

            # Adding in vector store
            self.vector_store.add_documents(documents=documents, ids=doc_ids)

        except Exception as e:
            logger.error(f"Failed to add resumes: {e}")

    def build_query_text(self, jd: dict[str, str | int | list[str]]) -> str:
        parts: list[str] = []

        title = jd.get("title")
        role = jd.get("role")
        skills = jd.get("skills", [])
        responsibilities = jd.get("responsibilities", [])
        experience = jd.get("experience_required")

        if title and role:
            parts.append(f"{title} ({role})")
        elif title:
            parts.append(title)
        elif role:
            parts.append(role)

        # Repeat role for stronger signal
        if role:
            parts.append(f"Looking for a {role}")

        if skills:
            parts.append(
                "Required skills include " + ", ".join(skills)
            )
            parts.append(
                "Experience working with " + ", ".join(skills)
            )

        if responsibilities:
            parts.append(
                "Key responsibilities include " +
                "; ".join(responsibilities)
            )

        if experience is not None:
            parts.append(
                f"Minimum {experience} years of relevant professional experience"
            )

            if experience >= 6:
                parts.append("Senior level position")
            elif experience <= 2:
                parts.append("Junior level position")
            else:
                parts.append("Mid level position")

        if jd.get("text"):
            parts.append(jd["text"])

        return ". ".join(parts)

    def build_filters(self, jd: dict) -> dict:
        """
        Build Pinecone metadata filters using normalized values.
        Filters applied:
        - experience (>=)
        - role_normalized (exact match)
        """

        filters: dict = {}

        exp = jd.get("experience_required")
        if exp is not None:
            filters["experience"] = {"$gte": int(exp)}

        normalized_role = normalize_role(jd.get("role"))
        if normalized_role:
            filters["role_normalized"] = normalized_role

        return filters

    def search_resumes(self, jd: Dict[str, Any]):
        query_text = self.build_query_text(jd)
        filters = self.build_filters(jd)

        results_with_score = self.vector_store.similarity_search_with_score(
            query_text, k=10, filter=filters
        )

        reranked_results = self.rerank(jd, results_with_score)

        return reranked_results

    def rerank(self, jd, results):
        ranked = []

        jd_skills = set(map(str.lower, jd.get("skills", [])))
        jd_role = (jd.get("role") or "").lower()

        for doc, base_score in results:
            score = base_score
            meta = doc.metadata

            # skill overlap boost
            resume_skills = set(map(str.lower, meta.get("skills", [])))
            overlap = len(jd_skills & resume_skills)
            score += 0.1 * overlap

            if (
                jd_role and jd_role in meta.get("role", "").lower()
            ):  # checking if jd_role is substring of resume_role
                score += 0.15

            ranked.append(
                {
                    "final_score": round(score, 4),
                    "base_score": round(base_score, 4),
                    "metadata": meta,
                    "page_content": doc.page_content,
                }
            )

        return sorted(ranked, key=lambda x: x["final_score"], reverse=True)
