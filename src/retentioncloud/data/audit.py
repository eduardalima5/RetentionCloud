
from pathlib import Path
import pandas as pd

# Diretório raiz do projeto
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "data" / "raw" / "BankChurners.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset nao encontrado: {DATA_PATH}"
    )

# Carregamento somente para auditoria
df = pd.read_csv(DATA_PATH)

print("\n=== 1. DIMENSOES ===")
print(f"Clientes/linhas: {df.shape[0]}")
print(f"Colunas: {df.shape[1]}")

print("\n=== 2. COLUNAS E TIPOS ===")
print(df.dtypes.to_string())

print("\n=== 3. QUALIDADE DOS IDENTIFICADORES ===")

if "CLIENTNUM" in df.columns:
    print("IDs unicos:", df["CLIENTNUM"].nunique())
    print("IDs duplicados:",
          df["CLIENTNUM"].duplicated().sum())
    print("IDs nulos:", df["CLIENTNUM"].isna().sum())

print("Linhas inteiramente duplicadas:",
      df.duplicated().sum())

print("\n=== 4. VALORES AUSENTES ===")

missing = df.isna().sum()
print(missing[missing > 0].sort_values(
    ascending=False
).to_string())

if missing.sum() == 0:
    print("Nenhum valor nulo identificado.")

print("\n=== 5. CATEGORIAS UNKNOWN ===")

categorical_cols = df.select_dtypes(
    include=["object", "str"]
).columns

for col in categorical_cols:
    unknown = (
        df[col].astype("string")
        .str.strip()
        .str.lower()
        .eq("unknown")
        .sum()
    )

    if unknown > 0:
        print(f"{col}: {unknown}")

print("\n=== 6. TARGET: ATTRITION_FLAG ===")

if "Attrition_Flag" not in df.columns:
    raise ValueError(
        "Coluna Attrition_Flag nao encontrada."
    )

target_counts = df["Attrition_Flag"].value_counts()
target_percent = (
    df["Attrition_Flag"]
    .value_counts(normalize=True)
    * 100
)

print("Contagem:")
print(target_counts.to_string())

print("\nPercentuais:")
print(target_percent.round(2).to_string())

print("\n=== 7. POSSIVEIS VAZAMENTOS ===")

leakage_cols = [
    col for col in df.columns
    if col.startswith("Naive_Bayes_Classifier_")
]

print("Colunas de outro classificador:")
print(leakage_cols)

excluded = [
    "CLIENTNUM",
    "Attrition_Flag",
    *leakage_cols
]

feature_cols = [
    col for col in df.columns
    if col not in excluded
]

print("\nQuantidade de features candidatas:",
      len(feature_cols))

print("\n=== 8. CONSISTENCIA FINANCEIRA ===")

financial_cols = [
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Trans_Amt",
    "Total_Trans_Ct"
]

for col in financial_cols:
    if col in df.columns:
        negative = (
            pd.to_numeric(df[col], errors="coerce") < 0
        ).sum()

        print(f"{col}: {negative} valores negativos")

if "Avg_Utilization_Ratio" in df.columns:
    utilization = pd.to_numeric(
        df["Avg_Utilization_Ratio"],
        errors="coerce"
    )

    invalid = (
        ((utilization < 0) | (utilization > 1))
        & utilization.notna()
    ).sum()

    print("Taxas de utilizacao fora de [0, 1]:",
          invalid)

print("\n=== AUDITORIA INICIAL CONCLUIDA ===")
