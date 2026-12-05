import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.models.baselines.lexicon_baseline import run_lexicon_baseline
from src.models.baselines.ml_baseline import train_baseline
from src.models.hybrid import load_merged_dataset, evaluate_group_kfold, train_hybrid

DATA_PATH = ROOT_DIR / "data" / "rt_sample.csv"
TTL_PATH = ROOT_DIR / "data" / "movies_knowledge_graph.ttl"


def main():
    print("=== 1. LEXIKOGRAFIKUS ALAPMODELL ===")
    run_lexicon_baseline(DATA_PATH)

    print("\n=== 2. SZÖVEGALAPÚ ML ALAPMODELL ===")
    train_baseline(DATA_PATH)

    print("\n=== 3. HIBRID MODELL ÉS GROUPKFOLD KIÉRTÉKELÉS ===")
    df = load_merged_dataset(DATA_PATH, TTL_PATH)
    train_hybrid(df=df)
    evaluate_group_kfold(df)


if __name__ == "__main__":
    main()
