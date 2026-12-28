
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    BASE_DIR / "data" / "interim"
    / "customers_clean.parquet"
)

SQL_PATH = (
    BASE_DIR / "sql" / "02_customer_features.sql"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_features.parquet"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Camada clean nao encontrada: {INPUT_PATH}"
    )

with duckdb.connect() as conn:

    # Registrar dados limpos como tabela virtual
    conn.read_parquet(
        str(INPUT_PATH)
    ).create_view("customers_clean")

    # Ler e executar SQL de features
    query = SQL_PATH.read_text(encoding="utf-8")
    result = conn.sql(query)

    df = result.df()

    feature_cols = [
        "avg_transaction_ticket",
        "monthly_transaction_frequency",
        "contacts_per_100_transactions",
        "inactive_months_share"
    ]

    # Testes de integridade
    assert len(df) == 10127, (
        "Quantidade de registros inesperada"
    )

    assert df["customer_id"].is_unique, (
        "Foram encontrados clientes duplicados"
    )

    assert df["churn"].isin([0, 1]).all(), (
        "Target invalido"
    )

    assert df[feature_cols].notna().all().all(), (
        "Features com valores ausentes"
    )

    assert (
        df[feature_cols] >= 0
    ).all().all(), (
        "Features com valores negativos"
    )

    # Exportar features
    result.write_parquet(
        str(OUTPUT_PATH),
        overwrite=True
    )

    print("=== FEATURE ENGINEERING ===")
    print("Registros:", len(df))
    print("Total de colunas:", len(df.columns))

    print("\n=== NOVAS FEATURES ===")
    print(
        df[feature_cols]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n=== PRIMEIROS REGISTROS ===")
    print(df[feature_cols].head().to_string())

    print("\nArquivo gerado:")
    print(OUTPUT_PATH)

    print("\nValidacoes concluidas!")
