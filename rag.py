"""
RAG Module — FAISS-based semantic retrieval over proposal examples.

Handles:
  - Loading proposal .txt files from data/
  - Chunking documents into sections
  - Creating SentenceTransformer embeddings
  - Building and persisting a FAISS index
  - Semantic search for the Research Agent
"""

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
INDEX_PATH = os.path.join(INDEX_DIR, "index.faiss")
META_PATH = os.path.join(INDEX_DIR, "metadata.pkl")

# ---------------------------------------------------------------------------
# Embedding model (loaded once)
# ---------------------------------------------------------------------------
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_document(text: str, source_name: str) -> list[dict]:
    """Split a proposal document into meaningful chunks by section separators."""
    chunks: list[dict] = []
    # Split on the '---' separator used in the proposal files
    raw_sections = text.split("---")
    for section in raw_sections:
        section = section.strip()
        if not section:
            continue
        # Try to extract a section heading (first non-empty line)
        lines = [l.strip() for l in section.splitlines() if l.strip()]
        if not lines:
            continue
        heading = lines[0].upper()
        # Determine section label
        section_label = "general"
        for keyword, label in [
            ("EXECUTIVE SUMMARY", "executive_summary"),
            ("OVERVIEW", "executive_summary"),
            ("PROPOSED SOLUTION", "solution"),
            ("WHAT WE WILL BUILD", "solution"),
            ("SOLUTION", "solution"),
            ("TIMELINE", "timeline"),
            ("BUDGET", "budget"),
            ("COST", "budget"),
            ("NEXT STEPS", "next_steps"),
            ("DELIVERABLES", "deliverables"),
            ("TEAM", "team"),
            ("INTEGRATIONS", "integrations"),
            ("ASSUMPTIONS", "assumptions"),
            ("DATA PRIVACY", "compliance"),
            ("COMPLIANCE", "compliance"),
            ("COVER", "cover"),
            ("PROPOSAL", "cover"),
        ]:
            if keyword in heading:
                section_label = label
                break

        chunks.append({
            "text": section,
            "source": source_name,
            "section": section_label,
        })
    return chunks


def _load_all_proposals() -> list[dict]:
    """Load every proposal_*.txt file from data/ and chunk them."""
    all_chunks: list[dict] = []
    if not os.path.isdir(DATA_DIR):
        return all_chunks
    for fname in sorted(os.listdir(DATA_DIR)):
        if fname.startswith("proposal_") and fname.endswith(".txt"):
            fpath = os.path.join(DATA_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            source_name = fname.replace(".txt", "")
            all_chunks.extend(_chunk_document(text, source_name))
    return all_chunks


# ---------------------------------------------------------------------------
# Index building and loading
# ---------------------------------------------------------------------------

def build_index(force: bool = False) -> tuple[faiss.Index, list[dict]]:
    """
    Build (or rebuild) the FAISS index from proposal files.
    Returns the FAISS index and the metadata list.
    """
    os.makedirs(INDEX_DIR, exist_ok=True)

    # If index already exists and we are not forcing, just load
    if not force and os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        return load_index()

    chunks = _load_all_proposals()
    if not chunks:
        raise FileNotFoundError(
            f"No proposal files found in {DATA_DIR}. "
            "Place proposal_*.txt files there first."
        )

    model = _get_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save
    faiss.write_index(index, INDEX_PATH)
    metadata = [{"source": c["source"], "section": c["section"], "text": c["text"]} for c in chunks]
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    return index, metadata


def load_index() -> tuple[faiss.Index, list[dict]]:
    """Load a previously saved FAISS index and its metadata."""
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        return build_index(force=True)
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Semantic search over the proposal knowledge base.

    Args:
        query: free-text query (e.g. industry + problem description)
        top_k: number of results to return

    Returns:
        List of dicts with keys: source, section, text, score
    """
    index, metadata = load_index()

    model = _get_model()
    query_vec = model.encode([query], convert_to_numpy=True).astype("float32")

    distances, indices = index.search(query_vec, min(top_k, len(metadata)))

    results: list[dict] = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        if idx == -1:
            continue
        meta = metadata[idx]
        results.append({
            "source": meta["source"],
            "section": meta["section"],
            "text": meta["text"],
            "score": float(dist),
        })
    return results


# ---------------------------------------------------------------------------
# Startup helper (called from app.py)
# ---------------------------------------------------------------------------

def ensure_index_ready() -> bool:
    """Build or load the FAISS index. Returns True on success."""
    try:
        build_index(force=False)
        return True
    except FileNotFoundError:
        return False
    except Exception:
        return False
