
from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


BASE_DIR = Path(__file__).resolve().parents[3]
SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Somente treino e validacao
train = duckdb.read_parquet(
    str(SPLIT_DIR / "train.parquet")
).df()

val = duckdb.read_parquet(
    str(SPLIT_DIR / "validation.parquet")
).df()

# Mesma selecao de features do baseline
EXCLUDED = {
    "customer_id",
    "churn",
    "gender",
    "customer_age",
    "avg_transaction_ticket",
    "monthly_transaction_frequency",
    "contacts_per_100_transactions",
    "inactive_months_share",
}

features = [
    col for col in train.columns
    if col not in EXCLUDED
]

assert len(features) == 17

X_train = train[features]
y_train = train["churn"]

X_val = val[features]
y_val = val["churn"]


def create_model():
    numeric_cols = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = [
        col for col in features
        if col not in numeric_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        )),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42,
        )),
    ])


print("=== TREINANDO MODELOS ===")

original = create_model()
original.fit(X_train, y_train)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

calibrated = CalibratedClassifierCV(
    estimator=create_model(),
    method="sigmoid",
    cv=cv,
    ensemble=False,
)

calibrated.fit(X_train, y_train)

print("Treinamento concluido!")

# Previsoes apenas na validacao
p_original = original.predict_proba(X_val)[:, 1]
p_calibrated = calibrated.predict_proba(X_val)[:, 1]


def evaluate(name, probabilities):
    return {
        "model": name,
        "brier": brier_score_loss(
            y_val, probabilities
        ),
        "log_loss": log_loss(
            y_val, probabilities
        ),
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "roc_auc": roc_auc_score(
            y_val, probabilities
        ),
    }


results = pd.DataFrame([
    evaluate("Original", p_original),
    evaluate("Calibrada", p_calibrated),
])

print("\n=== COMPARACAO DE CALIBRACAO ===")
print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

results.to_csv(
    REPORT_DIR / "calibration_metrics.csv",
    index=False,
)


# Curvas de calibracao
fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Calibracao perfeita",
)

for name, probabilities in [
    ("Original", p_original),
    ("Calibrada", p_calibrated),
]:
    observed, predicted = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        label=name,
    )

ax.set_title("Calibracao das probabilidades de churn")
ax.set_xlabel("Probabilidade media prevista")
ax.set_ylabel("Frequencia observada de churn")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "probability_calibration.png"
)

plt.savefig(figure_path, dpi=150)
plt.close(fig)


# Preservar as duas alternativas para comparacao
scores = val[["customer_id", "churn"]].copy()

scores["probability_original"] = p_original
scores["probability_calibrated"] = p_calibrated

scores.to_csv(
    REPORT_DIR / "validation_calibration_scores.csv",
    index=False,
)

print("\n=== ARQUIVOS GERADOS ===")
print(REPORT_DIR / "calibration_metrics.csv")
print(figure_path)
print(
    REPORT_DIR / "validation_calibration_scores.csv"
)

print("\nConjunto de teste permanece intocado.")
