"""Where the project's data lives. Every script takes its paths from here.

    data/
      pdfs/               source documents (one PDF per document version)
      corpus.json         manifest: version, effective dates and access groups per PDF
      eval_questions.json evaluation questions for the RAG system
      chunks.jsonl        chunk store written by ingest (read by the RAG layer)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", PROJECT_ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"
MANIFEST_PATH = DATA_DIR / "corpus.json"
EVAL_QUESTIONS_PATH = DATA_DIR / "eval_questions.json"
CHUNKS_PATH = Path(os.getenv("RAG_CORPUS_PATH", DATA_DIR / "chunks.jsonl"))
