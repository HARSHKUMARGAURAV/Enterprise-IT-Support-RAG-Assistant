"""Central configuration. Everything tunable lives here."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"
STATE_PATH = INDEX_DIR / "index_state.json"
TICKETS_CSV = DATA_DIR / "tickets" / "support_tickets.csv"
DB_PATH = DATA_DIR / "app.db"
GOLDEN_PATH = DATA_DIR / "golden.jsonl"

# ---- models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_MIN_INTERVAL_SEC = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4"))

# ---- chunking (characters; ~4 chars per token)
CHUNK_CHARS = 2000      # ~500 tokens
CHUNK_OVERLAP_CHARS = 300  # ~75 tokens

# ---- retrieval
DENSE_K = 20
BM25_K = 20
RRF_K = 60
FUSED_K = 30
RERANK_TOP_N = 5
MAX_CHUNKS_PER_DOC = 4
CONTEXT_TOKEN_BUDGET = 3000
MIN_FILTERED_RESULTS = 5     # if the product filter returns fewer, fall back to no filter
ISSUE_TYPE_BOOST = 1.15

# ---- validation / escalation (tune on your golden set!)
RERANK_SCORE_THRESHOLD = 0.15   # sigmoid score of best chunk
MIN_CONFIDENCE = 0.4

# ---- access control (role -> allowed access_level values)
ROLE_ACCESS = {
    "guest": ["public"],
    "employee": ["public", "internal"],
    "it_engineer": ["public", "internal", "confidential"],
}
# demo tokens for the API (replace with real auth / SSO in production)
DEMO_USERS = {
    "guest-token": {"user": "guest", "role": "guest"},
    "employee-token": {"user": "alice", "role": "employee"},
    "engineer-token": {"user": "bob", "role": "it_engineer"},
}
