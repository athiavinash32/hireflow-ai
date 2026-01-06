from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path
from dotenv import load_dotenv
import os

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

class AppConfig(BaseSettings):
    """Minimal application configuration (only what's used)."""

    PINECONE_API_KEY: str = Field(default="", env="PINECONE_API_KEY")
    PINECONE_INDEX_NAME: str = Field(default="hireflow-resumes", env="PINECONE_INDEX_NAME") # hireflow or hireflow-resumes
    PINECONE_DIMENSION: int = Field(default=384, env="PINECONE_DIMENSION")
    PINECONE_METRIC: str = Field(default="cosine", env="PINECONE_METRIC")

    GOOGLE_API_KEY: str = Field(default="", env="GOOGLE_API_KEY")
    AZURE_OPENAI_KEY: str = Field(..., validation_alias="AZURE_OPENAI_KEY")

    # in pydantic v2 -> use validation_alias for different names as env is ignored
    # LLM_MODEL: str = Field(..., env="GOOGLE_MODEL_FLASH")
    LLM_MODEL: str = Field(..., validation_alias="GOOGLE_MODEL_FLASH")  

    MAX_TEXT_LENGTH: int = Field(default=4000, env="MAX_TEXT_LENGTH")

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


config = AppConfig()

GOOGLE_API_KEY = config.GOOGLE_API_KEY
LLM_MODEL = config.LLM_MODEL
AZURE_OPENAI_KEY = config.AZURE_OPENAI_KEY

PINECONE_API_KEY = config.PINECONE_API_KEY
PINECONE_INDEX_NAME = config.PINECONE_INDEX_NAME
PINECONE_DIMENSION = config.PINECONE_DIMENSION
PINECONE_METRIC = config.PINECONE_METRIC

MAX_TEXT_LENGTH = config.MAX_TEXT_LENGTH

if __name__ == "__main__":

    print("\n=== PYDANTIC CONFIG CHECK ===")
    print("config.LLM_MODEL          :", config.LLM_MODEL)
    print("config.GOOGLE_API_KEY     :", "SET" if config.GOOGLE_API_KEY else "NOT SET")
