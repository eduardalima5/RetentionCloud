
from pathlib import Path

import duckdb
import numpy as np
import pytest


BASE_DIR = Path(__file__).resolve().parents[1]

SPLIT_DIR = (
    BASE_DIR / "data" / "processed" / "splits"
)

FEATURE_COLS = [
    "avg_transaction_ticket",
    "monthly_transaction_frequency",
    "contacts_per_100_transactions",
    "inactive_months_share",
]


@pytest.fixture(scope="module")
def datasets():
    """Carrega treino e validacao uma vez por execucao."""

    train_path = SPLIT_DIR / "train.parquet"
    val_path = SPLIT_DIR / "validation.parquet"

    assert train_path.exists(), "Treinamento nao encontrado"
    assert val_path.exists(), "Validacao nao encontrada"

    train = duckdb.read_parquet(str(train_path)).df()
    val = duckdb.read_parquet(str(val_path)).df()

    return train, val


def test_schema_and_dimensions(datasets):
    """Confirma que o esquema nao mudou."""

    train, val = datasets

    assert len(train) == 6075
    assert len(val) == 2026

    assert len(train.columns) == 25
    assert list(train.columns) == list(val.columns)

    required = {
        "customer_id",
        "churn",
        "total_trans_ct",
        "total_trans_amt",
        *FEATURE_COLS,
    }

    assert required.issubset(train.columns)

    # Colunas que poderiam vazar informacao do target
    assert not any(
        "naive_bayes_classifier" in col.lower()
        for col in train.columns
    )


def test_customer_ids_are_independent(datasets):
    """Nao pode haver clientes repetidos entre conjuntos."""

    train, val = datasets

    assert train["customer_id"].is_unique
    assert val["customer_id"].is_unique

    assert train["customer_id"].notna().all()
    assert val["customer_id"].notna().all()

    train_ids = set(train["customer_id"])
    val_ids = set(val["customer_id"])

    assert train_ids.isdisjoint(val_ids)


def test_target_and_features(datasets):
    """Valida os rotulos e as features calculadas."""

    train, val = datasets

    for df in [train, val]:

        assert set(df["churn"].unique()) == {0, 1}

        churn_rate = df["churn"].mean()

        assert 0.15 <= churn_rate <= 0.17

        assert df[FEATURE_COLS].notna().all().all()

        assert (df[FEATURE_COLS] >= 0).all().all()


def test_financial_consistency(datasets):
    """Confere relacoes financeiras esperadas."""

    train, val = datasets

    for df in [train, val]:

        assert (df["credit_limit"] > 0).all()

        assert (
            df["total_revolving_bal"]
            <= df["credit_limit"]
        ).all()

        expected_available = (
            df["credit_limit"]
            - df["total_revolving_bal"]
        )

        assert np.allclose(
            df["avg_open_to_buy"],
            expected_available,
            atol=0.10,
            rtol=0,
        )

        expected_utilization = (
            df["total_revolving_bal"]
            / df["credit_limit"]
        )

        assert np.allclose(
            df["avg_utilization_ratio"],
            expected_utilization,
            atol=0.01,
            rtol=0,
        )
