"""
Run clustering on both bibliographic and semantic spaces.

This script loads papers, references, and embeddings, then applies clustering
in both citation and semantic spaces using UMAP + HDBSCAN.

Output files:
    - results/umap2_bc.npy: 2D UMAP in bibliographic space
    - results/umap30_bc.npy: 30D UMAP in bibliographic space
    - results/umap2_sem.npy: 2D UMAP in semantic space
    - results/umap30_sem.npy: 30D UMAP in semantic space
    - results/labels_bc.npy: Bibliographic cluster labels
    - results/labels_sem.npy: Semantic cluster labels

Usage:
    python -m src.run_clustering
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import umap
import hdbscan
from .config import (
    DATA_DIR, RESULTS_DIR, SEED, N_SVD, UMAP_NEIGHBORS,
    UMAP_MIN_DIST_2D, UMAP_MIN_DIST_30D, MIN_CLUSTER_SIZE_BC, MIN_CLUSTER_SIZE_SEM,
    MIN_SAMPLES_SEM
)


def build_bibliographic_matrix(papers_df, refs_df):
    """Build bibliographic coupling matrix from citation network."""
    # Create DOI to index mapping
    doi_to_idx = {doi: idx for idx, doi in enumerate(papers_df["doi"])}
    n_papers = len(papers_df)
    
    # Initialize coupling matrix
    B_bc = np.zeros((n_papers, n_papers))
    
    # Build coupling matrix: papers that cite the same references
    refs_grouped = refs_df.groupby("source_doi")["target_doi"].apply(set)
    
    for source_doi, refs_set in refs_grouped.items():
        if source_doi not in doi_to_idx:
            continue
        source_idx = doi_to_idx[source_doi]
        
        # Find other papers that cite the same references
        for other_source, other_refs in refs_grouped.items():
            if other_source not in doi_to_idx:
                continue
            other_idx = doi_to_idx[other_source]
            
            # Bibliographic coupling = number of shared references
            shared = len(refs_set & other_refs)
            if shared > 0:
                B_bc[source_idx, other_idx] += shared
    
    # Normalize to cosine similarity
    from sklearn.preprocessing import normalize
    B_bc = normalize(B_bc, norm='l2', axis=1)
    
    return B_bc


def cluster_bibliographic(papers_df, refs_df):
    """Cluster in bibliographic space."""
    print("\n=== Bibliographic Clustering ===")
    
    print("Building bibliographic coupling matrix...")
    B_bc = build_bibliographic_matrix(papers_df, refs_df)
    print(f"Matrix shape: {B_bc.shape}")
    
    # SVD
    print(f"Applying SVD (n_components={N_SVD})...")
    B_bc_200 = TruncatedSVD(
        n_components=N_SVD, random_state=SEED
    ).fit_transform(B_bc)
    
    # UMAP 2D
    print("Applying UMAP (2D for visualization)...")
    umap2_bc = umap.UMAP(
        n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST_2D,
        metric="cosine", random_state=SEED
    ).fit_transform(B_bc_200)
    
    # UMAP 30D
    print("Applying UMAP (30D for clustering)...")
    umap30_bc = umap.UMAP(
        n_neighbors=UMAP_NEIGHBORS, n_components=30, min_dist=UMAP_MIN_DIST_30D,
        metric="cosine", random_state=SEED
    ).fit_transform(B_bc_200)
    
    # HDBSCAN
    print(f"Clustering with HDBSCAN (min_cluster_size={MIN_CLUSTER_SIZE_BC})...")
    clusterer_bc = hdbscan.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE_BC, min_samples=1,
        cluster_selection_method="eom", prediction_data=True
    )
    labels_bc = clusterer_bc.fit_predict(umap30_bc)
    probas_bc = clusterer_bc.probabilities_
    
    n_clusters = len(set(labels_bc)) - (1 if -1 in labels_bc else 0)
    n_noise = int(np.sum(labels_bc == -1))
    print(f"✓ Clusters: {n_clusters} | Noise points: {n_noise}")
    
    return B_bc_200, umap2_bc, umap30_bc, labels_bc, probas_bc


def cluster_semantic(embeddings):
    """Cluster in semantic space."""
    print("\n=== Semantic Clustering ===")
    
    # SVD
    print(f"Applying SVD (n_components={N_SVD})...")
    E_200 = TruncatedSVD(
        n_components=N_SVD, random_state=SEED
    ).fit_transform(embeddings)
    
    # UMAP 2D
    print("Applying UMAP (2D for visualization)...")
    umap2_sem = umap.UMAP(
        n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST_2D,
        metric="cosine", random_state=SEED
    ).fit_transform(E_200)
    
    # UMAP 30D
    print("Applying UMAP (30D for clustering)...")
    umap30_sem = umap.UMAP(
        n_neighbors=UMAP_NEIGHBORS, n_components=30, min_dist=UMAP_MIN_DIST_30D,
        metric="cosine", random_state=SEED
    ).fit_transform(E_200)
    
    # HDBSCAN
    print(
        f"Clustering with HDBSCAN (min_cluster_size={MIN_CLUSTER_SIZE_SEM}, "
        f"min_samples={MIN_SAMPLES_SEM})..."
    )
    clusterer_sem = hdbscan.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE_SEM, min_samples=MIN_SAMPLES_SEM,
        cluster_selection_method="eom", prediction_data=True
    )
    labels_sem = clusterer_sem.fit_predict(umap30_sem)
    probas_sem = clusterer_sem.probabilities_
    
    n_clusters = len(set(labels_sem)) - (1 if -1 in labels_sem else 0)
    n_noise = int(np.sum(labels_sem == -1))
    print(f"✓ Clusters: {n_clusters} | Noise points: {n_noise}")
    
    return E_200, umap2_sem, umap30_sem, labels_sem, probas_sem


def main():
    # Ensure directories exist
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    papers_file = DATA_DIR / "papers.csv"
    refs_file = DATA_DIR / "refs.csv"
    embeddings_file = RESULTS_DIR / "embeddings.npy"
    
    if not papers_file.exists():
        raise FileNotFoundError(f"Papers file not found: {papers_file}")
    if not refs_file.exists():
        raise FileNotFoundError(f"References file not found: {refs_file}")
    if not embeddings_file.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")
    
    print(f"Loading papers from {papers_file}...")
    papers = pd.read_csv(papers_file)
    
    print(f"Loading references from {refs_file}...")
    refs = pd.read_csv(refs_file)
    
    print(f"Loading embeddings from {embeddings_file}...")
    embeddings = np.load(embeddings_file)
    
    print(f"\nLoaded: {len(papers)} papers, {len(refs)} references, embeddings shape {embeddings.shape}")
    
    # Clustering
    B_bc_200, umap2_bc, umap30_bc, labels_bc, probas_bc = cluster_bibliographic(papers, refs)
    E_200, umap2_sem, umap30_sem, labels_sem, probas_sem = cluster_semantic(embeddings)
    
    # Save results
    print("\n=== Saving Results ===")
    np.save(RESULTS_DIR / "B_bc_200.npy", B_bc_200)
    np.save(RESULTS_DIR / "E_200.npy", E_200)
    np.save(RESULTS_DIR / "umap2_bc.npy", umap2_bc)
    np.save(RESULTS_DIR / "umap30_bc.npy", umap30_bc)
    np.save(RESULTS_DIR / "umap2_sem.npy", umap2_sem)
    np.save(RESULTS_DIR / "umap30_sem.npy", umap30_sem)
    np.save(RESULTS_DIR / "labels_bc.npy", labels_bc)
    np.save(RESULTS_DIR / "labels_sem.npy", labels_sem)
    np.save(RESULTS_DIR / "probas_bc.npy", probas_bc)
    np.save(RESULTS_DIR / "probas_sem.npy", probas_sem)
    print("✓ All files saved to results/")

if __name__ == "__main__":
    main()
