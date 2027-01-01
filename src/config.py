# src/config.py
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys & Database URI
NVIDIA_API_KEY     = os.getenv("NVIDIA_API_KEY")
COHERE_API_KEY     = os.getenv("COHERE_API_KEY")
GROQ_API_KEY       = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MONGO_URI          = os.getenv("MONGO_URI")

# Admin Authentication (stored locally in admin_credentials.json; optional env fallback)
ADMIN_CREDENTIALS_FILE = os.getenv("ADMIN_CREDENTIALS_FILE", "admin_credentials.json")
ADMIN_USERNAME         = (os.getenv("ADMIN_USERNAME") or "").strip()
ADMIN_PASSWORD         = os.getenv("ADMIN_PASSWORD") or ""
ADMIN_PASSWORD_HASH    = (os.getenv("ADMIN_PASSWORD_HASH") or "").strip()
ADMIN_SECRET           = (os.getenv("ADMIN_SECRET") or "").strip()

# MongoDB Atlas Configuration
MONGO_DB_NAME                 = "knowledge_rag"
MONGO_COLLECTION_PYPDF        = "rag_papers_pypdf"
MONGO_COLLECTION_LLAMAPARSE   = "rag_papers_llamaparse"
MONGO_VECTOR_INDEX_NAME       = "vector_index"
MONGO_SEARCH_INDEX_NAME       = "search_index"

# Models
EMBED_MODEL    = "perplexity/pplx-embed-v1-4b"
LLM_MODEL      = "nvidia/nemotron-3.5-lightning-30b-a3b"
GROQ_LLM_MODEL = "openai/gpt-oss-120b"

# Chunking
CHUNK_SIZE    = 900
CHUNK_OVERLAP = 70 

# Retrieval & Relevance Gating
RETRIEVE_K                 = 20   # fetch before rerank
RERANK_TOP_N               = 5    # keep after rerank
COHERE_RELEVANCE_THRESHOLD = 0.05 # Calibrated cutoff (Suite A max 0.0006 vs Suite B min 0.1257)

# Vector Store (PyPDF Standard)
CHROMA_DIR      = "./chroma_db"
COLLECTION_NAME = "rag_papers"
BM25_PKL        = "bm25.pkl"
INDEXED_LOG     = "indexed_files.txt"

# Vector Store (LlamaParse Markdown)
CHROMA_DIR_LLAMAPARSE      = "./chroma_db_llamaparse"
COLLECTION_NAME_LLAMAPARSE = "rag_papers_llamaparse"
BM25_PKL_LLAMAPARSE        = "bm25_llamaparse.pkl"
INDEXED_LOG_LLAMAPARSE     = "indexed_llamaparse_files.txt"

# Docs folders
DOCS_DIR        = "./docs"
PARSED_DOCS_DIR = "./parsed_docs/llamaparse"

