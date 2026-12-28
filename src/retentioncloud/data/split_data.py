
from pathlib import Path

import duckdb
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_features.parquet"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# 1. Carregar dados processados
df = duckdb.read_parquet(str(INPUT_PATH)).df()

assert df["customer_id"].is_unique
assert df["churn"].isin([0, 1]).all()


# 2. Separar 20% para teste
train_val, test = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df["churn"]
)


# 3. Separar 20% do total para validacao
# 25% dos 80% restantes = 20% do total
train, val = train_test_split(
    train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=train_val["churn"]
)


# 4. Verificar separacao dos clientes
train_ids = set(train["customer_id"])
val_ids = set(val["customer_id"])
test_ids = set(test["customer_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

assert len(train) + len(val) + len(test) == len(df)


# 5. Salvar conjuntos separados
splits = {
    "train": train,
    "validation": val,
    "test": test
}

for name, subset in splits.items():
    path = OUTPUT_DIR / f"{name}.parquet"

    duckdb.from_df(subset).write_parquet(
        str(path),
        overwrite=True
    )

    churn_rate = subset["churn"].mean() * 100

    print(f"\n=== {name.upper()} ===")
    print("Registros:", len(subset))
    print(f"Taxa de churn: {churn_rate:.2f}%")
    print("Arquivo:", path)


print("\n=== VERIFICACOES ===")
print("Nenhum cliente compartilhado entre conjuntos.")
print("Todos os registros foram preservados.")
print("Separacao concluida!")
