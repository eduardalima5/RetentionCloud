
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    BASE_DIR / "reports"
    / "validation_model_scores.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "reports"
    / "business_model_comparison.csv"
)

# Premissas hipoteticas
MARGIN = 600.0
CONTACT_COST = 30.0
EFFECTIVENESS = 0.15
MAX_CONTACTS = 300

df = pd.read_csv(INPUT_PATH)

MODELS = {
    "Logistic Regression": "probability_logistic",
    "LightGBM": "probability_lightgbm",
}

# Validacoes
assert len(df) == 2026
assert df["customer_id"].is_unique
assert df["churn"].isin([0, 1]).all()

for column in MODELS.values():
    assert df[column].notna().all()
    assert df[column].between(0, 1).all()

assert 0 <= EFFECTIVENESS <= 1
assert MARGIN > 0
assert CONTACT_COST > 0
assert MAX_CONTACTS > 0

results = []

print("=== COMPARACAO FINANCEIRA ===")

for model_name, probability_column in MODELS.items():

    customers = df[
        ["customer_id", "churn", probability_column]
    ].copy()

    customers = customers.rename(
        columns={probability_column: "risk"}
    )

    # Beneficio liquido esperado de cada contato.
    # Selecao utiliza somente as probabilidades.
    customers["expected_net_individual"] = (
        customers["risk"] * EFFECTIVENESS * MARGIN
        - CONTACT_COST
    )

    # Excluir contatos sem beneficio esperado positivo.
    candidates = customers[
        customers["expected_net_individual"] > 0
    ]

    # Priorizar maiores beneficios, respeitando capacidade.
    selected = (
        candidates
        .sort_values(
            ["expected_net_individual", "customer_id"],
            ascending=[False, True],
        )
        .head(MAX_CONTACTS)
    )

    contacts = len(selected)
    cost = contacts * CONTACT_COST

    # Projecao baseada nas probabilidades do modelo.
    expected_churn = selected["risk"].sum()
    expected_retained = expected_churn * EFFECTIVENESS

    expected_benefit = expected_retained * MARGIN
    expected_net = expected_benefit - cost

    roi = (
        expected_net / cost * 100
        if cost > 0
        else None
    )

    # Auditoria retrospectiva:
    # os rotulos NAO foram usados para selecionar.
    historical_churn = int(selected["churn"].sum())

    results.append({
        "model": model_name,
        "contacts": contacts,
        "historical_churn": historical_churn,
        "expected_churn": round(expected_churn, 2),
        "expected_retained": round(expected_retained, 2),
        "cost": round(cost, 2),
        "expected_net": round(expected_net, 2),
        "expected_roi_pct": (
            round(roi, 2) if roi is not None else None
        ),
    })

results_df = pd.DataFrame(results)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nArquivo gerado:")
print(OUTPUT_PATH)

print("\nConjunto de teste nao utilizado.")
