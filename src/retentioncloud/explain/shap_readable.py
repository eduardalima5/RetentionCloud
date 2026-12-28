
from pathlib import Path
import json

import duckdb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


BASE_DIR = Path(__file__).resolve().parents[3]
FIGURE_DIR = BASE_DIR / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Carregar o modelo ja treinado e congelado
model = joblib.load(
    BASE_DIR / "models" / "lightgbm_full_v1.joblib"
)

metadata = json.loads(
    (
        BASE_DIR / "models"
        / "lightgbm_full_v1_metadata.json"
    ).read_text(encoding="utf-8")
)

train = duckdb.read_parquet(
    str(
        BASE_DIR / "data" / "processed"
        / "splits" / "train.parquet"
    )
).df()

# Mesma amostra usada na analise SHAP anterior
sample = train[metadata["features"]].sample(
    n=300,
    random_state=42
)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

encoded = preprocessor.transform(sample)

if hasattr(encoded, "toarray"):
    encoded = encoded.toarray()

feature_names = list(
    preprocessor.get_feature_names_out()
)

encoded_df = pd.DataFrame(
    encoded,
    columns=feature_names,
    index=sample.index
)


# Traducao das variaveis
NUMERIC_LABELS = {
    "dependent_count": "Numero de dependentes",
    "months_on_book": "Tempo como cliente (meses)",
    "total_relationship_count": "Produtos com o banco",
    "months_inactive_12_mon": "Meses inativos",
    "contacts_count_12_mon": "Contatos com o banco",
    "credit_limit": "Limite de credito",
    "total_revolving_bal": "Saldo rotativo",
    "avg_open_to_buy": "Credito disponivel",
    "total_amt_chng_q4_q1": "Variacao no valor transacionado",
    "total_trans_amt": "Valor total transacionado",
    "total_trans_ct": "Quantidade de transacoes",
    "total_ct_chng_q4_q1": "Variacao na quantidade de transacoes",
    "avg_utilization_ratio": "Utilizacao do credito",
}

CATEGORY_LABELS = {
    "education_level": "Escolaridade",
    "marital_status": "Estado civil",
    "income_category": "Faixa de renda",
    "card_category": "Categoria do cartao",
}


def friendly_name(name):
    if name.startswith("numeric__"):
        original = name.split("__", 1)[1]
        return NUMERIC_LABELS.get(original, original)

    for column, label in CATEGORY_LABELS.items():
        prefix = f"categorical__{column}_"

        if name.startswith(prefix):
            category = name[len(prefix):]
            return f"{label}: {category}"

    return name


friendly_names = [
    friendly_name(name)
    for name in feature_names
]


# Calcular SHAP usando o modelo salvo
print("=== GERANDO EXPLICACOES ===")

explainer = shap.TreeExplainer(
    classifier,
    model_output="raw"
)

explanations = explainer(encoded_df)

if np.asarray(explanations.values).ndim == 3:
    explanations = explanations[:, :, 1]


# Valores reais apenas para exibicao
display_data = encoded_df.to_numpy(
    dtype=object
).copy()

for column_index, name in enumerate(feature_names):
    if name.startswith("numeric__"):
        original = name.split("__", 1)[1]

        display_data[:, column_index] = (
            sample[original].to_numpy()
        )


# Criar explicacao com nomes e valores legiveis
readable = shap.Explanation(
    values=np.asarray(explanations.values),
    base_values=explanations.base_values,
    data=explanations.data,
    display_data=display_data,  # type: ignore[arg-type]
    feature_names=friendly_names
)


# Grafico global
shap.plots.beeswarm(
    readable,
    max_display=14,
    show=False
)

plt.title("RetentionCloud - Importancia global")
plt.savefig(
    FIGURE_DIR / "shap_beeswarm_readable.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close("all")


# Escolher o mesmo perfil de risco do exemplo
probabilities = model.predict_proba(sample)[:, 1]

position = int(
    np.argmin(np.abs(probabilities - 0.80))
)

customer_explanation = readable[position]
probability = float(probabilities[position])

# Conferir se as atribuicoes continuam corretas
raw_output = (
    float(np.asarray(
        customer_explanation.base_values
    ).item())
    + float(np.asarray(customer_explanation.values).sum())
)

reconstructed = 1 / (1 + np.exp(-raw_output))

assert np.isclose(
    probability,
    reconstructed,
    atol=1e-5
)

# Grafico individual
shap.plots.waterfall(
    customer_explanation,
    max_display=12,
    show=False
)

plt.title("Explicacao do risco de churn")
plt.savefig(
    FIGURE_DIR / "shap_waterfall_readable.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close("all")


print(f"Risco estimado: {probability:.4%}")
print(f"Risco reconstruido: {reconstructed:.4%}")

print("\nGraficos gerados:")
print(FIGURE_DIR / "shap_beeswarm_readable.png")
print(FIGURE_DIR / "shap_waterfall_readable.png")

print("\nModelo nao foi retreinado.")
print("Teste e validacao nao utilizados.")
