
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = BASE_DIR / "data" / "raw" / "BankChurners.csv"
SQL_PATH = BASE_DIR / "sql" / "01_clean_customers.sql"
OUTPUT_PATH = BASE_DIR / "data" / "interim" / "customers_clean.parquet"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with duckdb.connect() as conn:

    # Registrar CSV original como uma view
    conn.read_csv(str(DATA_PATH)).create_view(
        "raw_customers"
    )

    # Executar SQL versionado
    query = SQL_PATH.read_text(encoding="utf-8")
    result = conn.sql(query)

    df = result.df()

    # Validacoes antes da exportacao
    assert len(df) == 10127, "Quantidade de clientes incorreta"
    assert len(df.columns) == 21, "Esquema inesperado"
    assert df["customer_id"].is_unique, "IDs duplicados"
    assert df["churn"].notna().all(), "Target invalido"

    # Exportar no formato Parquet
    result.write_parquet(
        str(OUTPUT_PATH),
        overwrite=True
    )

    print("=== CAMADA CLEAN ===")
    print("Registros:", len(df))
    print("Colunas:", len(df.columns))
    print("\nDistribuicao de churn:")
    print(df["churn"].value_counts())
    print("\nArquivo gerado:")
    print(OUTPUT_PATH)
