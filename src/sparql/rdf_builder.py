import time
from pathlib import Path
import pandas as pd
from rdflib import Graph, URIRef, Literal, Namespace, RDF, RDFS, XSD

from src.sparql.wikidata_enricher import fetch_movie_data

#Saját RDF névtér definiálása a lokális tudásgráfhoz
EX_NAMESPACE = Namespace("http://example.org/rotten_tomatoes/")

#Olyan címek amelyek másként szerepelnek a Rotten Tomatoes adatfájlban és a Wikidata oldalon
TITLE_MAPPING = {
    "Birds of Prey (And the Fantabulous Emancipation of One Harley Quinn)": "Birds of Prey",
    "Mission: Impossible - Fallout": "Mission: Impossible – Fallout",
    "Once Upon a Time In Hollywood": "Once Upon a Time in Hollywood",
    "Parasite (Gisaengchung)": "Parasite",
    "Portrait of a Lady on Fire (Portrait de la jeune fille en feu)": "Portrait of a Lady on Fire",
    "Precious: Based on the Novel Push by Sapphire": "Precious",
    "Shoplifters (Manbiki kazoku)": "Shoplifters",
    "Red": "RED",
    "Ricki And The Flash": "Ricki and the Flash",
    "Rogue One: A Star Wars Story": "Rogue One",
    "Star Wars: Episode I - The Phantom Menace": "Star Wars: Episode I – The Phantom Menace",
    "Star Wars: Episode II - Attack of the Clones": "Star Wars: Episode II – Attack of the Clones",
    "Star Wars: Episode III - Revenge of the Sith": "Star Wars: Episode III – Revenge of the Sith",
    "Star Wars: Episode VII - The Force Awakens": "Star Wars: Episode VII – The Force Awakens",
    "Star Wars: The Last Jedi": "Star Wars: Episode VIII – The Last Jedi",
    "Star Wars: The Rise of Skywalker": "Star Wars: Episode IX – The Rise of Skywalker",
}
# Egyedi filmekből lokális RDF tudásgráf felépítése és kimentése  .ttl és számszerűsített CSV formátumban.
def build_local_rdf_graph(df_sample_path: Path, output_ttl_path: Path, output_csv_path: Path):
    print(f"Adatbázis betöltése: {df_sample_path}")
    df = pd.read_csv(df_sample_path)

    # Egyedi filmek kinyerése évszámmal együtt
    unique_movies = df[['rotten_tomatoes_link','movie_title','original_release_date']].drop_duplicates(subset='rotten_tomatoes_link')
    print(f"Összesen {len(unique_movies)} egyedi film feldolgozása")

    # Lokális RDF gráf inicializálása
    g = Graph()
    g.bind("ex", EX_NAMESPACE)
    if output_ttl_path.exists():
        g.parse(str(output_ttl_path), format="turtle")
        print(f"Meglévő gráf betöltve ({len(g)} tripla).")

    if output_csv_path.exists():
        existing_df = pd.read_csv(output_csv_path)
        extracted_rows = existing_df.to_dict('records')
        processed_links = set(existing_df['rotten_tomatoes_link'])
        print(f"Már feldolgozott filmek száma: {len(processed_links)}")
    else:
        extracted_rows = []
        processed_links = set()

    for idx,row in enumerate(unique_movies.itertuples(),1):
        rt_link = row.rotten_tomatoes_link
        if rt_link in processed_links:
            continue

        title =row.movie_title
        if title in TITLE_MAPPING:
            title = TITLE_MAPPING[title]

        # Évszám kinyerése
        year = int(str(row.original_release_date)[:4])
        data =fetch_movie_data(title,year)

        if data and data.get("wikidata_uri"):
            movie_node = URIRef(data.get("wikidata_uri"))

            # Tulajdonságok és  metaadatok hozzáadása az RDF tudásgráfhoz
            g.add((movie_node, RDF.type, EX_NAMESPACE.Movie))
            g.add((movie_node, RDFS.label, Literal(title, lang="en")))
            g.add((movie_node, EX_NAMESPACE.rtlink, Literal(rt_link)))
            g.add((movie_node, EX_NAMESPACE.directorName, Literal(data["director_name"])))
            g.add((movie_node, EX_NAMESPACE.directorAwardsPos, Literal(data["director_awards_pos"], datatype=XSD.integer)))
            g.add((movie_node, EX_NAMESPACE.directorAwardsNeg, Literal(data["director_awards_neg"], datatype=XSD.integer)))
            g.add((movie_node, EX_NAMESPACE.filmAwardsPos, Literal(data["film_awards_pos"], datatype=XSD.integer)))
            g.add((movie_node, EX_NAMESPACE.filmAwardsNeg, Literal(data["film_awards_neg"], datatype=XSD.integer)))
            g.add((movie_node, EX_NAMESPACE.hasNegAward, Literal(data["has_neg_award"], datatype=XSD.integer)))
            for genre in [gn.strip() for gn in data["genres"].split(",") if gn.strip()]:
                g.add((movie_node, EX_NAMESPACE.hasGenre, Literal(genre)))

            # ML feature tábla bővítése az új változókkal
            extracted_rows.append({
                "rotten_tomatoes_link": rt_link,
                "wikidata_uri": data["wikidata_uri"],
                "director_name": data["director_name"],
                "director_awards_pos": data["director_awards_pos"],
                "director_awards_neg": data["director_awards_neg"],
                "film_awards_pos": data["film_awards_pos"],
                "film_awards_neg": data["film_awards_neg"],
                "has_neg_award": data["has_neg_award"],
                "wikidata_genres": data["genres"]
            })
            print( f"  -> Sikeres kinyerés! Film díjak (poz/neg): {data['film_awards_pos']}/{data['film_awards_neg']} | Rendező ({data['director_name']}) díjai(poz/neg): {data['director_awards_pos']}/{data['director_awards_neg']}")
        else:
            print("  -> Nem található a Wikidatán (vagy hiba történt), alapértelmezett (0) értékek beállítása.")


        # Biztonsági várakozás a Wikidata rate limit (HTTP 429) ellen.
        time.sleep(5)

    # Lokális RDF tudásgráf mentése szabványos Turtle (.ttl) formátumban
    g.serialize(destination=str(output_ttl_path), format='turtle')
    print(f"\nLokális RDF tudásgráf elmentve : {output_ttl_path}")

    # Számszerűsített feature tábla mentése a gyors ML betöltéshez
    features_df = pd.DataFrame(extracted_rows)
    features_df.to_csv(output_csv_path, index=False)
    print(f"Kinyert Wikidata jellemzők elmentve({len(g)} tripla): {output_csv_path}")

if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parents[2]
    input_csv = ROOT_DIR / "data" / "rt_sample.csv"
    output_ttl = ROOT_DIR / "data" / "movies_knowledge_graph.ttl"
    output_features = ROOT_DIR / "data" / "wikidata_features.csv"
    build_local_rdf_graph(input_csv, output_ttl, output_features)