# Semantic Mapping of Philosophy

This repository contains the code, data artifacts, and analysis notebook for a project on the structure of recent philosophy.

The project compares two different ways of mapping philosophy papers:

1. a **citation space**, based on **bibliographic coupling**;
2. a **semantic space**, based on **text embeddings** computed from paper titles and abstracts.

The goal is to assess how far these two representations agree, whether semantic clusters are less well-defined than citation-based ones, and whether papers that are semantically close are often citationally distant.

This repository should be understood as a **research companion repository**: it contains the computational pipeline together with an analysis notebook designed to make the results inspectable and reproducible.

## Research overview

The project addresses three main questions:

1. **Do citation-based and semantic representations group papers in the same way?**
2. **Are semantic clusters less sharply defined than citation-based clusters?**
3. **Do semantically similar papers sometimes belong to different citation traditions?**

To answer these questions, the project builds two parallel representations of a corpus of philosophy papers published in selected journals between 2015 and 2025, and compares them through clustering, visualization, and quantitative metrics.

## Main findings

The comparison between the citation space and the semantic space suggests three main results:

- the two clusterings show only limited to moderate agreement;
- clusters in the semantic space appear less well-defined than clusters in the citation space;
- a non-trivial proportion of semantically close papers are citationally distant.

Taken together, these results suggest that semantic and citation-based representations capture partly different aspects of the structure of recent philosophy.

## Repository structure

```text
mapping_philosophy/
├── src/
│   ├── build_dataset.py
│   ├── compute_embeddings.py
│   ├── run_clustering.py
│   ├── config.py
│   └── __init__.py
├── notebooks/
│   └── analysis.ipynb
├── data/
│   ├── papers.csv
│   ├── refs.csv
│   └── ...
├── paper/
│   └── NLP_term_paper_Meregalli_Riccardo.pdf
├── requirements.txt
└── README.md
```

## Main files

- `src/build_dataset.py`  
  Builds the dataset from Crossref metadata.

- `src/compute_embeddings.py`  
  Generates semantic embeddings from titles and abstracts.

- `src/run_clustering.py`  
  Builds the citation and semantic spaces, reduces dimensionality, and computes clusters.

- `notebooks/analysis.ipynb`  
  Main notebook for labeling, visualization, and evaluation.

- `paper/NLP_term_paper_Meregalli_Riccardo.pdf`  
  The accompanying paper.

## Setup

Clone the repository and install dependencies:

```bash
git clone <repo-url>
cd mapping_philosophy
pip install -r requirements.txt
```

For the Crossref API, set:

```bash
export CROSSREF_MAILTO=your.email@example.com
```

On PowerShell:

```powershell
$env:CROSSREF_MAILTO="your.email@example.com"
```

## Usage

### Inspect the project with existing artifacts

If the processed data and results are already present, open the analysis notebook directly:

```bash
jupyter notebook notebooks/analysis.ipynb
```

### Recompute the pipeline

Run the three main steps in sequence:

```bash
python -m src.build_dataset
python -m src.compute_embeddings
python -m src.run_clustering
```

Then open:

```bash
jupyter notebook notebooks/analysis.ipynb
```

## Reproducibility

The project uses a fixed random seed (`SEED=42`), but exact outputs may still depend on:

- the data retrieved from Crossref;
- package and model versions;
- the behavior of dimensionality reduction and clustering libraries across environments.

For this reason, the repository supports two modes of use:

- **inspection of frozen artifacts**, to reproduce the analysis as presented;
- **recomputation from scratch**, to rerun the full pipeline.

## Paper

The repository accompanies the paper included in:

`paper/NLP_term_paper_Meregalli_Riccardo.pdf`

The paper provides the full methodological rationale, the philosophical motivation, and the interpretation of the results.
