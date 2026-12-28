
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = (
    BASE_DIR / "reports" / "validation_scores.csv"
)

# Premissas financeiras hipoteticas
MARGIN_PER_RETENTION = 600.0
CONTACT_COST = 30.0
RETENTION_SUCCESS_RATE = 0.15
MAX_CONTACTS = 300

# Carregar probabilidades da validacao
df = pd.read_csv(DATA_PATH)

required_columns = {
    "customer_id",
    "churn",
    "churn_probability"
}

assert required_columns.issubset(df.columns)
assert df["customer_id"].is_unique
assert df["churn"].isin([0, 1]).all()
assert df["churn_probability"].notna().all()
assert df["churn_probability"].between(0, 1).all()
assert 0 <= RETENTION_SUCCESS_RATE <= 1
assert CONTACT_COST > 0
assert MARGIN_PER_RETENTION > 0

benefit_per_churn = (
    RETENTION_SUCCESS_RATE * MARGIN_PER_RETENTION
)

break_even_probability = (
    CONTACT_COST / benefit_per_churn
)

print("=== CENARIO FINANCEIRO ===")
print(f"Margem por retencao: R$ {MARGIN_PER_RETENTION:.2f}")
print(f"Custo por contato: R$ {CONTACT_COST:.2f}")
print(f"Eficacia assumida: {RETENTION_SUCCESS_RATE:.0%}")
print(f"Capacidade maxima: {MAX_CONTACTS}")
print(f"Risco de equilibrio: {break_even_probability:.2%}")


def evaluate_campaign(selected, policy_name):
    contacts = len(selected)

    # Estes resultados historicos servem apenas
    # para diagnostico retrospectivo.
    historical_churn = int(selected["churn"].sum())
    false_positives = contacts - historical_churn

    # Estimativa para tomada de decisao:
    # utiliza probabilidades, nao os rotulos reais.
    expected_benefit = (
        selected["churn_probability"].sum()
        * benefit_per_churn
    )

    total_cost = contacts * CONTACT_COST
    expected_net = expected_benefit - total_cost

    expected_roi = (
        expected_net / total_cost * 100
        if total_cost > 0 else 0.0
    )

    # Cenario retrospectivo hipotetico:
    # nao e lucro real de campanha.
    scenario_net_with_labels = (
        historical_churn * benefit_per_churn
        - total_cost
    )

    return {
        "policy": policy_name,
        "contacts": contacts,
        "historical_churn": historical_churn,
        "false_positives": false_positives,
        "expected_net": round(expected_net, 2),
        "expected_roi_pct": round(expected_roi, 2),
        "scenario_net_with_labels": round(
            scenario_net_with_labels, 2
        )
    }


print("\n=== COMPARACAO DE THRESHOLDS ===")

results = []

for threshold in [0.20, 0.30, 0.40, 0.50, 0.60]:
    selected = df[
        df["churn_probability"] >= threshold
    ]

    results.append(
        evaluate_campaign(
            selected,
            f"Threshold {threshold:.2f}"
        )
    )


# Politica alternativa:
# selecionar os 300 clientes com maior risco.
top_k = df.nlargest(
    MAX_CONTACTS,
    "churn_probability"
)

results.append(
    evaluate_campaign(
        top_k,
        f"Top-{MAX_CONTACTS}"
    )
)

# Politica economica:
# selecionar somente clientes cujo beneficio
# individual esperado seja positivo.
economic_candidates = df[
    df["churn_probability"] > break_even_probability
]

economic_selection = economic_candidates.nlargest(
    MAX_CONTACTS,
    "churn_probability"
)

results.append(
    evaluate_campaign(
        economic_selection,
        "Top-K economico"
    )
)

result_df = pd.DataFrame(results)

print(
    result_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n=== MELHOR POLITICA VIAVEL ===")

viable = result_df[
    result_df["contacts"] <= MAX_CONTACTS
]

best = viable.sort_values(
    "expected_net",
    ascending=False
).iloc[0]

print("Politica:", best["policy"])
print("Contatos:", int(best["contacts"]))
print(
    "Resultado liquido esperado: "
    f"R$ {best['expected_net']:.2f}"
)
print(
    f"ROI esperado: {best['expected_roi_pct']:.2f}%"
)

print("\nSIMULACAO CONCLUIDA")
