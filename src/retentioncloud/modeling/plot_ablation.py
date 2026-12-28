
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    BASE_DIR / "reports"
    / "leakage_ablation_results.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "reports" / "figures"
    / "ablation_ap.png"
)

df = pd.read_csv(INPUT_PATH)

labels = {
    "Completo": "Modelo completo (17)",
    "Sem atividade recente": "Sem atividade recente (11)",
    "Perfil conservador": "Perfil conservador (7)",
}

df["label"] = df["experiment"].map(labels)

assert df["label"].notna().all()

fig, ax = plt.subplots(figsize=(8, 3.2))

bars = ax.barh(
    df["label"].to_numpy(),
    df["average_precision"].to_numpy(),
)

ax.invert_yaxis()
ax.set_xlim(0, 1.08)

ax.set_xlabel("Average Precision na validação")
ax.set_title("Impacto da remoção de variáveis")

for bar, value in zip(
    bars,
    df["average_precision"],
):
    ax.text(
        value + 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.3f}",
        va="center",
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(
    OUTPUT_PATH,
    dpi=180,
    bbox_inches="tight",
)

plt.close(fig)

print("Gráfico salvo em:", OUTPUT_PATH)
