
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "data" / "raw" / "BankChurners.csv"

df = pd.read_csv(DATA_PATH)

print("=== 1. CATEGORIAS ===")

categorical_cols = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category"
]

for col in categorical_cols:
    print(f"\n{col}")
    print(df[col].value_counts().to_string())


print("\n=== 2. INTERVALOS NUMERICOS ===")

numeric_cols = [
    "Customer_Age",
    "Months_on_book",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Trans_Amt",
    "Total_Trans_Ct"
]

for col in numeric_cols:
    print(
        f"{col}: "
        f"min={df[col].min()}, "
        f"max={df[col].max()}"
    )


print("\n=== 3. CONSISTENCIA FINANCEIRA ===")

# Saldo rotativo não deveria superar o limite
inconsistentes = (
    df["Total_Revolving_Bal"] > df["Credit_Limit"]
)

print(
    "Saldo rotativo maior que limite:",
    inconsistentes.sum()
)

# Conferir a relação esperada para crédito disponível
open_to_buy_esperado = (
    df["Credit_Limit"] - df["Total_Revolving_Bal"]
)

diferenca = (
    df["Avg_Open_To_Buy"] - open_to_buy_esperado
).abs()

print(
    "Diferencas no credito disponivel (> 0.10):",
    (diferenca > 0.10).sum()
)

# Conferir relação entre utilização e saldo
utilizacao_esperada = (
    df["Total_Revolving_Bal"] / df["Credit_Limit"]
)

diferenca_utilizacao = (
    df["Avg_Utilization_Ratio"] - utilizacao_esperada
).abs()

print(
    "Diferencas na utilizacao (> 0.01):",
    (diferenca_utilizacao > 0.01).sum()
)


print("\n=== 4. CHURN POR CATEGORIA UNKNOWN ===")

for col in [
    "Education_Level",
    "Income_Category",
    "Marital_Status"
]:
    unknown = df[col].eq("Unknown")

    taxa_unknown = (
        df.loc[unknown, "Attrition_Flag"]
        .eq("Attrited Customer")
        .mean() * 100
    )

    taxa_conhecida = (
        df.loc[~unknown, "Attrition_Flag"]
        .eq("Attrited Customer")
        .mean() * 100
    )

    print(
        f"{col}: "
        f"Unknown={taxa_unknown:.2f}% | "
        f"Conhecido={taxa_conhecida:.2f}%"
    )

print("\n=== VALIDACAO CONCLUIDA ===")
