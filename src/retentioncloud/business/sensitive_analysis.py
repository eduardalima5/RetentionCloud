
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = (
    BASE_DIR / "reports" / "validation_scores.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "reports" / "sensitivity_results.csv"
)

MAX_CONTACTS = 300

df = pd.read_csv(DATA_PATH)

assert df["customer_id"].is_unique
assert df["churn_probability"].between(0, 1).all()
assert df["churn_probability"].notna().all()

# Ordenar clientes pela probabilidade de churn
df = df.sort_values(
    "churn_probability",
    ascending=False
).reset_index(drop=True)

# Cenarios hipoteticos
scenarios = [
    {
        "name": "Base",
        "margin": 600,
        "cost": 30,
        "effectiveness": 0.15
    },
    {
        "name": "Custo de contato maior",
        "margin": 600,
        "cost": 50,
        "effectiveness": 0.15
    },
    {
        "name": "Custo de contato menor",
        "margin": 600,
        "cost": 20,
        "effectiveness": 0.15
    },
    {
        "name": "Eficacia menor",
        "margin": 600,
        "cost": 30,
        "effectiveness": 0.05
    },
    {
        "name": "Eficacia maior",
        "margin": 600,
        "cost": 30,
        "effectiveness": 0.25
    },
    {
        "name": "Margem menor",
        "margin": 300,
        "cost": 30,
        "effectiveness": 0.15
    },
    {
        "name": "Margem maior",
        "margin": 900,
        "cost": 30,
        "effectiveness": 0.15
    },
]

results = []

for scenario in scenarios:

    margin = scenario["margin"]
    cost = scenario["cost"]
    effectiveness = scenario["effectiveness"]

    # Beneficio incremental esperado por cliente
    expected_benefit = (
        df["churn_probability"]
        * effectiveness
        * margin
    )

    expected_net_individual = expected_benefit - cost

    candidates = df.assign(
        expected_net_individual=expected_net_individual
    )

    # Selecionar apenas contatos economicamente positivos
    candidates = candidates[
        candidates["expected_net_individual"] > 0
    ]

    # Priorizar os maiores beneficios esperados
    selected = candidates.nlargest(
        MAX_CONTACTS,
        "expected_net_individual"
    )

    contacts = len(selected)
    total_cost = contacts * cost

    expected_net = selected[
        "expected_net_individual"
    ].sum()

    expected_roi = (
        expected_net / total_cost * 100
        if total_cost > 0
        else None
    )

    break_even = (
        cost / (effectiveness * margin)
        if effectiveness * margin > 0
        else float("inf")
    )

    results.append({
        "scenario": scenario["name"],
        "break_even_probability": round(break_even, 4),
        "contacts": contacts,
        "expected_net": round(expected_net, 2),
        "expected_roi_pct": (
            round(expected_roi, 2)
            if expected_roi is not None
            else None
        )
    })

result_df = pd.DataFrame(results)

print("\n=== ANALISE DE SENSIBILIDADE ===")
print(result_df.to_string(index=False))

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nArquivo gerado:")
print(OUTPUT_PATH)
