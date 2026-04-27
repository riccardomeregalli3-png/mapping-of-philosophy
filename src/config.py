import os
from pathlib import Path

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", "data/"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results/"))
SRC_DIR = Path("src/")

# Dataset params
YEAR_FROM = 2015
YEAR_TO = 2025
REF_MIN = 10

# Embedding params
EMBEDDING_MODEL = "intfloat/e5-base-v2"

# Clustering params
SEED = 42
N_SVD = 200
UMAP_NEIGHBORS = 50
UMAP_MIN_DIST_2D = 0.2
UMAP_MIN_DIST_30D = 0.0
MIN_CLUSTER_SIZE_BC = 100
MIN_CLUSTER_SIZE_SEM = 70
MIN_SAMPLES_SEM = 5

# API
CROSSREF_MAILTO = os.getenv("CROSSREF_MAILTO", "")