
from pathlib import Path
import json

import duckdb
import joblib
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = BASE_DIR / "models" / "lightgbm_full_v1.joblib"
METADATA_PATH = (
    BASE_DIR / "models" / "lightgbm_full_v1_metadata.json"
)
TEST_PATH = (
    BASE_DIR / "data" / "processed"
    / "splits" / "test.parquet"
)
OUTPUT_PATH = BASE_DIR / "reports" / "final_test_results.json"

# Politica definida antes da avaliacao final
MAX_CONTACTS = 300
CONTACT_COST = 30.0
MARGIN = 600.0
EFFECTIVENESS = 0.15

# Evitar reavaliacoes acidentais do teste
if OUTPUT_PATH.exists():
    raise FileExistsError(
        "A avaliacao final ja foi registrada em "
        f"{OUTPUT_PATH}. Consulte o resultado existente."
    )

# 1. Carregar modelo congelado
model = joblib.load(MODEL_PATH)

metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

features = metadata["features"]

assert len(features) == 17

# 2. Carregar teste pela primeira vez
test = duckdb.read_parquet(str(TEST_PATH)).df()

assert len(test) == 2026
assert test["customer_id"].is_unique
assert test["churn"].isin([0, 1]).all()
assert set(features).issubset(test.columns)

X_test = test[features]
y_test = test["churn"]

# 3. Inferencia sem treinamento
probabilities = model.predict_proba(X_test)[:, 1]

assert np.isfinite(probabilities).all()
assert np.all((probabilities >= 0) & (probabilities <= 1))

metrics = {
    "average_precision": float(
        average_precision_score(y_test, probabilities)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, probabilities)
    ),
    "brier": float(
        brier_score_loss(y_test, probabilities)
    ),
    "log_loss": float(
        log_loss(y_test, probabilities)
    ),
}

print("=== AVALIACAO FINAL - LIGHTGBM ===")
print("Clientes:", len(test))
print(f"Taxa de churn: {y_test.mean():.2%}")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# 4. Aplicar politica Top-K economica congelada
customers = test[["customer_id", "churn"]].copy()
customers["risk"] = probabilities

customers["expected_net_individual"] = (
    customers["risk"] * EFFECTIVENESS * MARGIN
    - CONTACT_COST
)

selected = (
    customers[
        customers["expected_net_individual"] > 0
    ]
    .sort_values(
        ["expected_net_individual", "customer_id"],
        ascending=[False, True]
    )
    .head(MAX_CONTACTS)
)

contacts = len(selected)
historical_churn = int(selected["churn"].sum())
total_churn = int(y_test.sum())

expected_churn = float(selected["risk"].sum())

cost = contacts * CONTACT_COST
expected_net = (
    expected_churn * EFFECTIVENESS * MARGIN
    - cost
)

roi = expected_net / cost * 100 if cost > 0 else None

campaign = {
    "contacts": contacts,
    "historical_churn": historical_churn,
    "precision_at_k": (
        historical_churn / contacts if contacts else None
    ),
    "recall_at_k": (
        historical_churn / total_churn if total_churn else None
    ),
    "expected_churn": expected_churn,
    "cost": cost,
    "expected_net": expected_net,
    "expected_roi_pct": roi,
}

print("\n=== POLITICA TOP-K - TESTE ===")
print("Contatos:", contacts)
print("Cancelamentos identificados:", historical_churn)
print("Total de cancelamentos:", total_churn)

if contacts:
    print(f"Precision@K: {historical_churn / contacts:.2%}")

if total_churn:
    print(f"Recall@K: {historical_churn / total_churn:.2%}")

print(f"Cancelamentos esperados: {expected_churn:.2f}")
print(f"Custo hipotetico: R$ {cost:.2f}")
print(f"Ganho liquido esperado: R$ {expected_net:.2f}")

if roi is not None:
    print(f"ROI esperado: {roi:.2f}%")

# 5. Registrar apenas resultados agregados
report = {
    "model_version": metadata["version"],
    "evaluation_type": "retrospective_holdout",
    "test_rows": len(test),
    "metrics": metrics,
    "campaign": campaign,
    "limitations": [
        "Temporal feature availability not verified.",
        "Financial assumptions are hypothetical.",
        "No measured causal retention uplift.",
    ],
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== AVALIACAO REGISTRADA ===")
print(OUTPUT_PATH)
print("Modelo nao foi retreinado ou ajustado.")
