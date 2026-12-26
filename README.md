# RottenTomatoesReviewer

An end-to-end machine learning and semantic web project that classifies **Rotten Tomatoes** critic reviews and predicts movie-level **Tomatometer** scores. It compares three approaches: a lexicon-based baseline, a TF-IDF logistic regression model, and a hybrid model enriched with a local **RDF knowledge graph** built via **Wikidata SPARQL** queries.

## Project Structure

```text
data/
├── rt_sample.csv                # Filtered sample dataset (top 150 most-reviewed movies)
└── movies_knowledge_graph.ttl   # Local RDF knowledge graph enriched with Wikidata metadata

src/
├── main.py                      # Entry point for training and evaluating all models
├── preprocess/
│   └── preprocess.py            # Data cleaning and joining of raw Kaggle tables
├── sparql/
│   ├── wikidata_enricher.py     # Wikidata SPARQL query logic
│   └── rdf_builder.py           # Builds and saves the local RDF graph (.ttl)
├── models/
│   ├── baselines/
│   │   ├── lexicon_baseline.py  # Lexicon-based baseline model
│   │   └── ml_baseline.py       # TF-IDF + Logistic Regression baseline
│   └── hybrid.py                # Hybrid model integrating RDF knowledge graph features
└── evaluator/
    └── evaluator.py             # Model evaluation and comparison
```

## Tech Stack

* **Language:** Python
* **Data & ML:** `pandas`, `numpy`, `scikit-learn`
* **Semantic Web & Knowledge Graph:** `rdflib`, `SPARQLWrapper` (Wikidata)

## Getting Started

### Prerequisites
* **Python** (3.10+ recommended)

### Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/balzs09/RottenTomatoesReviewer.git](https://github.com/balzs09/RottenTomatoesReviewer.git)
   cd RottenTomatoesReviewer
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn rdflib SPARQLWrapper
   ```

### Running the Project
Since the preprocessed sample dataset (`data/rt_sample.csv`) and the local RDF knowledge graph (`data/movies_knowledge_graph.ttl`) are already included in the repository, you can run the training and evaluation directly:

```bash
python src/main.py
```
