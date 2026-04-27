"""
Generate semantic embeddings for papers using E5-base model.

This script loads papers from data/papers.csv and generates semantic embeddings
for each paper (title + abstract). Embeddings are saved to results/embeddings.npy.

Usage:
    python -m src.compute_embeddings
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from .config import DATA_DIR, RESULTS_DIR, EMBEDDING_MODEL, SEED

def main():
    # Ensure directories exist
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load papers
    papers_file = DATA_DIR / "papers.csv"
    if not papers_file.exists():
        raise FileNotFoundError(f"Papers file not found: {papers_file}")
    
    print(f"Loading papers from {papers_file}...")
    papers = pd.read_csv(papers_file)
    print(f"Loaded {len(papers)} papers")
    
    # Create embeddings
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Combine title and abstract
    texts = (
        papers["title"].fillna("") + " " + papers["abstract"].fillna("")
    ).tolist()
    
    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Generated embeddings shape: {embeddings.shape}")
    
    # Save embeddings
    output_file = RESULTS_DIR / "embeddings.npy"
    print(f"Saving embeddings to {output_file}...")
    np.save(output_file, embeddings)
    print(f"✓ Embeddings saved")

if __name__ == "__main__":
    main()
