"""Shared constants for TMDB access, features, and model training."""

from pathlib import Path

# --- TMDB / HTTP ---
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_API_KEY_ENV_VAR = "API_KEY"

# --- OpenAI (optional taste-map narrative) ---
OPENAI_API_KEY_ENV_VAR = "OPENAI_API_KEY"
OPENAI_MODEL_ENV_VAR = "OPENAI_MODEL"
OPENAI_API_BASE_ENV_VAR = "OPENAI_API_BASE_URL"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_NARRATIVE_MAX_TOKENS = 450
OPENAI_REQUEST_TIMEOUT_S = 60
TMDB_DEFAULT_HEADERS = {
    "Accept": "application/json",
}
TMDB_REQUEST_TIMEOUT_S = 30
TMDB_CACHE_SLEEP_S = 0.25
TMDB_MAX_RETRIES = 6
TMDB_RETRY_BACKOFF_S = 2.0
CACHE_DIR = Path(__file__).resolve().parents[2] / "tmdb_cache"

# --- Data paths ---
DEFAULT_RATINGS_PATH = "../inputs/ratings.csv"
DEFAULT_MODEL_PATH = "./letterboxd_tmdb_rating_model.joblib"

# --- Target / split ---
TARGET_COLUMN = "Rating"
DEFAULT_TEST_SIZE = 0.2
N_FOLDS = 3

# --- Sentence embeddings ---
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDING_PCA_COMPONENTS = 32
EMBEDDING_CACHE_FILE = "text_embeddings_v2.csv"
WATCHED_EMBEDDING_CACHE_FILE = "text_embeddings_watched.csv"
WATCHED_UMAP_CACHE_FILE = "watched_umap_coords.csv"
UNIVERSE_EMBEDDING_CACHE_FILE = "text_embeddings_universe.csv"
UNIVERSE_UMAP_CACHE_FILE = "universe_umap_coords.csv"
UNIVERSE_CATALOG_FILE = "tmdb_universe_catalog.csv"
DEFAULT_UNIVERSE_MAX_FILMS = 8000
UNIVERSE_MIN_VOTE_COUNT = 50
RATED_UMAP_CACHE_FILE = "text_umap_coords_v2.csv"
DEFAULT_N_CLUSTERS = 6

# --- Feature columns ---
TEXT_FEATURE_COLUMNS = [
    "overview",
    "keywords",
    "people_text",
    "genres",
    "production_countries",
    "original_language",
]
NUMERIC_FEATURES = [
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
    "log_budget",
    "log_revenue",
    "log_vote_count",
    "genres_count",
    "countries_count",
    "release_year_tmdb",
]
CATEGORICAL_FEATURES = ["original_language"]
TOP_CAST_COUNT = 5

# --- Model / TF-IDF ---
TFIDF_OVERVIEW_MAX_FEATURES = 2500
TFIDF_KEYWORDS_MAX_FEATURES = 1500
TFIDF_PEOPLE_MAX_FEATURES = 1500
TFIDF_PIPE_MAX_FEATURES = 800
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
RIDGE_ALPHA = 2.0
HGB_SVD_COMPONENTS = 100
RANDOM_STATE = 42
SPARSE_THRESHOLD = 0.3

# --- Predictions / evaluation ---
RATING_CLIP_MIN = 0.5
RATING_CLIP_MAX = 5.0
DEFAULT_SNAP_STEP = 0.5
