
from pathlib import Path

import duckdb

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[3]
SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"

# Carregar exclusivamente treino e validacao
train = duckdb.read_parquet(
    str(SPLIT_DIR / "train.parquet")
).df()

validation = duckdb.read_parquet(
    str(SPLIT_DIR / "validation.parquet")
).df()

# Target e variaveis que nao participarao do baseline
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

assert len(features) == 17, "Quantidade inesperada de features"

X_train = train[features]
y_train = train["churn"]

X_val = validation[features]
y_val = validation["churn"]

# Identificar os tipos de variaveis
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in features
    if col not in numeric_features
]

print("=== FEATURES ===")
print("Numericas:", numeric_features)
print("Categoricas:", categorical_features)

# Transformacoes numericas
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Transformacoes categoricas
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

# Modelo de regressao logistica
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    )),
])

# Referencia: predicao baseada na frequencia de churn
dummy = DummyClassifier(strategy="prior")

print("\n=== TREINAMENTO ===")
dummy.fit(X_train, y_train)
model.fit(X_train, y_train)

print("Modelos treinados com sucesso!")


def evaluate(name, estimator):
    probabilities = estimator.predict_proba(X_val)[:, 1]

    # Threshold 0.5 usado apenas como referencia inicial
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print(f"\n=== {name} ===")
    print(
        "Average Precision:",
        round(average_precision_score(y_val, probabilities), 4)
    )
    print(
        "ROC-AUC:",
        round(roc_auc_score(y_val, probabilities), 4)
    )
    print(
        "Precision:",
        round(precision_score(
            y_val, predictions, zero_division=0
        ), 4)
    )
    print(
        "Recall:",
        round(recall_score(
            y_val, predictions, zero_division=0
        ), 4)
    )
    print(
        "F1-score:",
        round(f1_score(
            y_val, predictions, zero_division=0
        ), 4)
    )
    print(
        "Brier Score:",
        round(brier_score_loss(y_val, probabilities), 4)
    )

    print(
        f"Matriz de confusao: "
        f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )


evaluate("DUMMY CLASSIFIER", dummy)
evaluate("LOGISTIC REGRESSION", model)

print("\n=== FINALIZADO ===")
print("Conjunto de teste nao utilizado.")



print("\n=== ANALISE DE THRESHOLDS ===")

# Probabilidades da regressao logistica na validacao
probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

print(
    f"{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<10}"
    f"{'Sinalizados':<14}"
    f"{'TP':<8}"
    f"{'FP':<8}"
    f"{'FN':<8}"
)

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    flagged = int(predictions.sum())

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<10.4f}"
        f"{flagged:<14}"
        f"{tp:<8}"
        f"{fp:<8}"
        f"{fn:<8}"
    )


# Salvar as probabilidades da validacao
# O conjunto de teste permanece intocado.

OUTPUT_PATH = (
    BASE_DIR / "reports" / "validation_scores.csv"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

validation_scores = validation[
    ["customer_id", "churn"]
].copy()

validation_scores["churn_probability"] = probabilities

# Validar a exportacao
assert len(validation_scores) == len(validation)
assert validation_scores["customer_id"].is_unique

assert validation_scores[
    "churn_probability"
].between(0, 1).all()

validation_scores.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n=== PREVISOES EXPORTADAS ===")
print("Clientes:", len(validation_scores))
print(validation_scores.head().to_string(index=False))
print("Arquivo:", OUTPUT_PATH)
