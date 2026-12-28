
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    BASE_DIR / "reports"
    / "validation_model_scores.csv"
)

FIGURE_PATH = (
    BASE_DIR / "reports" / "figures"
    / "lightgbm_calibration.png"
)

df = pd.read_csv(INPUT_PATH)

assert len(df) == 2026
assert df["customer_id"].is_unique
assert df["churn"].isin([0, 1]).all()

models = {
    "Regressao Logistica": "probability_logistic",
    "LightGBM": "probability_lightgbm",
}

fig, ax = plt.subplots(figsize=(7, 6))

# Referencia: probabilidades perfeitamente calibradas
ax.plot(
    [0, 1],
    [0, 1],
    "--",
    label="Calibracao perfeita"
)

print("=== COMPARACAO DE CALIBRACAO ===")

for name, column in models.items():

    probabilities = df[column]

    assert probabilities.notna().all()
    assert probabilities.between(0, 1).all()

    observed, predicted = calibration_curve(
        df["churn"],
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    brier = brier_score_loss(
        df["churn"],
        probabilities
    )

    print(f"{name}: Brier={brier:.4f}")

    ax.plot(
        predicted,
        observed,
        marker="o",
        label=name
    )


ax.set_title("Retenção - Calibracao dos modelos")
ax.set_xlabel("Probabilidade media prevista")
ax.set_ylabel("Taxa de churn observada")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.3)

FIGURE_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.tight_layout()
plt.savefig(FIGURE_PATH, dpi=150)
plt.close()


# Analisar as faixas de risco do LightGBM
df["risk_decile"] = pd.qcut(
    df["probability_lightgbm"],
    q=10,
    duplicates="drop"
)

summary = (
    df.groupby("risk_decile", observed=True)
    .agg(
        clients=("churn", "size"),
        predicted_risk=(
            "probability_lightgbm", "mean"
        ),
        observed_churn=("churn", "mean")
    )
    .reset_index(drop=True)
)

print("\n=== CALIBRACAO POR DECIS - LIGHTGBM ===")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nGrafico gerado:")
print(FIGURE_PATH)

print("\nConjunto de teste nao utilizado.")
