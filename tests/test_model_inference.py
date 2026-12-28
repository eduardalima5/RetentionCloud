
from pathlib import Path
import json

import duckdb
import joblib
import numpy as np
import pytest


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" / "lightgbm_full_v1.joblib"
)

METADATA_PATH = (
    BASE_DIR / "models"
    / "lightgbm_full_v1_metadata.json"
)

TRAIN_PATH = (
    BASE_DIR / "data" / "processed"
    / "splits" / "train.parquet"
)


@pytest.fixture(scope="module")
def model_data():
    """Carrega o modelo salvo e amostras do treino."""

    assert MODEL_PATH.exists()
    assert METADATA_PATH.exists()

    model = joblib.load(MODEL_PATH)

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    train = duckdb.read_parquet(
        str(TRAIN_PATH)
    ).df()

    features = metadata["features"]

    X = train[features].sample(
        n=30,
        random_state=42,
    )

    return model, metadata, X


def test_model_feature_contract(model_data):
    """O modelo deve receber as features corretas."""

    model, metadata, X = model_data

    expected = metadata["features"]

    actual = list(
        model.named_steps[
            "preprocessor"
        ].feature_names_in_
    )

    assert len(expected) == 17
    assert expected == actual
    assert list(X.columns) == expected

    # Colunas proibidas na inferencia
    assert "churn" not in expected
    assert "customer_id" not in expected

    assert not any(
        "naive_bayes_classifier" in col.lower()
        for col in expected
    )


def test_probability_output(model_data):
    """As probabilidades precisam ser validas."""

    model, metadata, X = model_data

    probabilities = model.predict_proba(X)

    # 30 clientes e duas classes: 0 e 1
    assert probabilities.shape == (30, 2)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # Probabilidades das duas classes somam 1
    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-10,
    )

    assert list(
        model.named_steps["classifier"].classes_
    ) == [0, 1]


def test_batch_vs_individual_prediction(model_data):
    """Inferencia individual e em lote devem coincidir."""

    model, metadata, X = model_data

    batch_predictions = (
        model.predict_proba(X)[:, 1]
    )

    individual_predictions = np.array([
        model.predict_proba(
            X.iloc[[i]]
        )[0, 1]
        for i in range(len(X))
    ])

    assert np.allclose(
        batch_predictions,
        individual_predictions,
        atol=1e-10,
    )
