import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# LLM provider: "openrouter" or "ollama"
API = os.getenv("API", "openrouter")
# Embedding provider: "openrouter" or "ollama" (Qwen3-Embedding-4B either way)
EMBEDDING_API = os.getenv("EMBEDDING_API", "openrouter")

# Execution model: every LLM call of ReAct-ExtrAct
EXECUTION_MODEL = os.getenv("EXECUTION_MODEL", "qwen/qwen3.5-9b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen/qwen3-embedding-4b")

# Ollama (API == "ollama" or EMBEDDING_API == "ollama")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EXECUTION_MODEL = os.getenv("OLLAMA_EXECUTION_MODEL", "qwen2.5:7b-instruct-q8_0")  # the 2025 paper's model
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:4b")

INPUT_PATH = os.getenv("INPUT_PATH", "./input")  # PDFs
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "./output")
# Docling parses, one JSON per paper (utils/docling_index.py); a PDF without one is parsed and saved here
PARSE_PATH = os.getenv("PARSE_PATH", "./parsed")
# Vector indexes, per LLM provider (2025: storage/<API>)
STORAGE_PATH = os.getenv("STORAGE_PATH") or os.path.join("./storage", API)

# Seconds of wall-clock time for one HTTP request to OpenRouter, the whole reply included (utils/models.py)
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180"))

# PDFs processed in parallel
CONCURRENCY = int(os.getenv("CONCURRENCY", "3"))
