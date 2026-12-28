
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[3]

SOURCE_PATH = (
    BASE_DIR / "reports"
    / "validation_model_scores.csv"
)

OUTPUT_DIR = BASE_DIR / "app" / "assets"
OUTPUT_PATH = OUTPUT_DIR / "validation_scores_demo.csv"


def main():
    # Carregar os resultados da validacao
    scores = pd.read_csv(SOURCE_PATH)

    probabilities = scores["probability_lightgbm"]

    assert probabilities.notna().all()
    assert probabilities.between(0, 1).all()

    # Criar IDs ficticios, sem copiar os originais
    demo = pd.DataFrame({
        "customer_id": range(1, len(scores) + 1),
        "probability_lightgbm": probabilities.to_numpy(),
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    demo.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.17g",
    )

    print("Arquivo gerado:", OUTPUT_PATH)
    print("Clientes:", len(demo))
    print("Colunas:", demo.columns.tolist())


if __name__ == "__main__":
    main()
