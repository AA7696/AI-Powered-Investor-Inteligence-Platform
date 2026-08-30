"""All configuration lives here. No other module reads the environment."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- paths ---
PDF_PATH = "data/raw_pdfs/2024_Apple.pdf"
MD_PATH = "data/markdown/2024_Apple.md"
PAGES = list(range(13, 23))  # the financial statements section

# --- the document we are ingesting ---
COMPANY = "Apple"
YEAR = 2024
SOURCE = "2024_Apple.pdf"

# --- chunking ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# --- vector store ---
CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "filings"

# --- language model ---
MODEL = "gpt-4o"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Add it to your .env file.")

#--- database ---
DB_PATH = "data/metrics.db"
