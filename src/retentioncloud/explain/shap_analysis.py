
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


BASE_DIR = Path(__file__).resolve().parents[3]

TRAIN_PATH = (
    BASE_DIR / "data" / "processed"
    / "splits" / "train.parquet"
)

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# 1. Usar apenas o conjunto de treinamento
train = duckdb.read_parquet(
    str(TRAIN_PATH)
).df()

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


# 2. Preparar os dados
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


# 3. Treinar o mesmo LightGBM dos experimentos
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )),
])

print("=== TREINANDO LIGHTGBM ===")

model.fit(X_train, y_train)
print("Modelo treinado!")


# 4. Selecionar 300 clientes para interpretacao
# Amostra do treino, sem consultar validacao ou teste
sample = X_train.sample(
    n=300,
    random_state=42,
)

encoded = model.named_steps[
    "preprocessor"
].transform(sample)

# Converter matriz esparsa, se necessario
if hasattr(encoded, "toarray"):
    encoded = encoded.toarray()

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

encoded_df = pd.DataFrame(
    encoded,
    columns=feature_names,
    index=sample.index,
)


# 5. Calcular os valores SHAP
print("\n=== CALCULANDO SHAP ===")

explainer = shap.TreeExplainer(
    model.named_steps["classifier"],
    model_output="raw",
)

explanations = explainer(encoded_df)

# Compatibilidade com saidas multiclasse
if explanations.values.ndim == 3:
    explanations = explanations[:, :, 1]

assert explanations.values.shape == encoded_df.shape


# 6. Importancia SHAP global
mean_abs_shap = np.abs(
    explanations.values
).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap,
})

importance_df = importance_df.sort_values(
    "mean_abs_shap",
    ascending=False,
)

print("\n=== SHAP GLOBAL ===")

print(
    importance_df.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

importance_df.to_csv(
    REPORT_DIR / "shap_global_importance.csv",
    index=False,
)


# 7. Grafico beeswarm
shap.plots.beeswarm(
    explanations,
    max_display=15,
    show=False,
)

plt.title("RetentionCloud - SHAP Global")
plt.tight_layout()

OUTPUT_FIGURE = (
    FIGURE_DIR / "shap_beeswarm.png"
)

plt.savefig(
    OUTPUT_FIGURE,
    dpi=150,
    bbox_inches="tight",
)

plt.close("all")

print("\n=== ARQUIVOS GERADOS ===")
print(REPORT_DIR / "shap_global_importance.csv")
print(OUTPUT_FIGURE)
print("\nValidacao e teste nao utilizados.")



# ==========================================
# 8. EXPLICACAO INDIVIDUAL COM SHAP
# ==========================================

print("\n=== SHAP INDIVIDUAL ===")

# Probabilidades dos 300 clientes da amostra
probabilities = model.predict_proba(sample)[:, 1]

# Escolher um cliente com risco proximo de 80%
# A escolha usa apenas a previsao do modelo.
chosen_position = int(
    np.argmin(np.abs(probabilities - 0.80))
)

customer = sample.iloc[[chosen_position]]
probability = float(
    probabilities[chosen_position]
)

# Explicacao SHAP correspondente
customer_explanation = explanations[chosen_position]

# Valor base + contribuicoes das features
base_value = float(
    np.asarray(customer_explanation.base_values).item()
)

shap_contributions = float(
    customer_explanation.values.sum()
)

shap_log_odds = base_value + shap_contributions

# Converter log-odds para probabilidade
reconstructed_probability = (
    1.0 / (1.0 + np.exp(-shap_log_odds))
)

# Verificar se o SHAP reconstruiu a predicao
assert np.isclose(
    reconstructed_probability,
    probability,
    atol=1e-5,
), "As contribuicoes SHAP nao reproduziram a previsao."

print(f"Probabilidade do modelo: {probability:.4%}")
print(
    "Probabilidade reconstruida via SHAP: "
    f"{reconstructed_probability:.4%}"
)

print("\nValores originais do cliente:")
print(
    customer[
        [
            "total_trans_ct",
            "total_trans_amt",
            "total_revolving_bal",
            "months_inactive_12_mon",
        ]
    ].to_string(index=False)
)

# Grafico waterfall
shap.plots.waterfall(
    customer_explanation,
    max_display=12,
    show=False,
)

WATERFALL_PATH = (
    FIGURE_DIR / "shap_waterfall_customer.png"
)

plt.savefig(
    WATERFALL_PATH,
    dpi=150,
    bbox_inches="tight",
)

plt.close("all")

print("\nGrafico gerado:")
print(WATERFALL_PATH)

print("\nExplicacao individual validada!")



# ==========================================
# 9. PERSISTENCIA DO MODELO
# ==========================================

import json
import joblib

print("\n=== SALVANDO MODELO ===")

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    MODEL_DIR / "lightgbm_full_v1.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "lightgbm_full_v1_metadata.json"
)

# Salvar pipeline completo:
# preprocessamento + classificador
joblib.dump(
    model,
    MODEL_PATH,
    compress=3
)

# Registrar como o modelo foi construido
metadata = {
    "model_name": "RetentionCloud LightGBM",
    "version": "1.0.0",
    "model_type": "LGBMClassifier",
    "target": "churn",
    "training_rows": len(train),
    "features": features,
    "random_state": 42,
    "validation_strategy": (
        "Treinamento nos 6075 registros de train. "
        "Comparacoes realizadas separadamente."
    ),
    "scope": (
        "Classificacao retrospectiva de churn. "
        "Nao validado como previsao antecipada."
    )
}

METADATA_PATH.write_text(
    json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# Teste: carregar modelo e reproduzir previsao
loaded_model = joblib.load(MODEL_PATH)

loaded_probability = float(
    loaded_model.predict_proba(customer)[0, 1]
)

assert np.isclose(
    probability,
    loaded_probability,
    atol=1e-10
), "Modelo recarregado produziu uma previsao diferente."

print("Modelo salvo:", MODEL_PATH)
print("Metadados:", METADATA_PATH)

print(
    f"Probabilidade antes: {probability:.4%}"
)
print(
    f"Probabilidade depois: {loaded_probability:.4%}"
)

print("\nPersistencia validada!")
