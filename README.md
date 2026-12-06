# Tudásgráffal támogatott Rotten Tomatoes filmkritika-elemzés

Gépi tanulási és szemantikus webes projekt, amely Rotten Tomatoes filmkritikákat osztályozza, valamint filmszintű Tomatometer-értékeket becsül lexikografikus alapmodell, TF-IDF logisztikus regresszió, illetve Wikidata SPARQL-lekérdezésekből épített lokális RDF tudásgráfra épülő hibrid modell segítségével.

## Projektsruktúra

* `data/` – Adatfájlok és a szemantikus tudásgráf:
  * `rt_sample.csv` – A 150 legtöbb kritikával rendelkező filmre szűrt mintaadathalmaz
  * `movies_knowledge_graph.ttl` – A Wikidatáról SPARQL-lekérdezésekkel kinyert metaadatokat tartalmazó lokális RDF tudásgráf
* `src/` – Forráskódok:
  * `main.py` – A modellek tanítását és kiértékelését futtató belépési pont
  * `preprocess/preprocess.py` – Adattisztítás és a Kaggle táblák összekapcsolása
  * `sparql/wikidata_enricher.py` – Wikidata SPARQL lekérdezés
  * `sparql/rdf_builder.py` – Az RDF tudásgráf felépítése és mentése (`.ttl`)
  * `models/baselines/lexicon_baseline.py` – Lexikografikus alapmodell
  * `models/baselines/ml_baseline.py` – TF-IDF alapú logisztikus regressziós modell
  * `models/hybrid.py` – Az RDF tudásgráf jellemzőit integráló hibrid modell
  * `evaluator/evaluator.py` – Modellek kiértékelése
  
## Telepítés

```bash
python -m venv .venv
source .venv/bin/activate  # Windows esetén: .venv\Scripts\activate
pip install pandas numpy scikit-learn rdflib SPARQLWrapper
```
## Futtatás

1. A nyers `rotten_tomatoes_movies.csv` és `rotten_tomatoes_critic_reviews.csv` fájlokat a [Kaggle Rotten Tomatoes](https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset) adathalmazból kell a `data/` mappába helyezni.
2. A 150 filmre szűrt mintaadathalmaz (`data/rt_sample.csv`) előállítása:
```bash
python src/preprocess/preprocess.py
```
3. A modellek futtatása és kiértékelése:
```bash
python src/main
```