
from pathlib import Path
import json

import pandas as pd
import streamlit as st

import altair as alt

import duckdb
import joblib

import shap
import numpy as np
import matplotlib.pyplot as plt


import sys

from retentioncloud.business.policy import select_campaign



BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"


st.set_page_config(
    page_title="RetentionCloud",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_reports():
    test_path = (
        REPORTS_DIR / "final_test_results.json"
    )

    validation_path = (
        REPORTS_DIR / "model_comparison.csv"
    )

    with test_path.open(
        "r", encoding="utf-8"
    ) as file:
        test_report = json.load(file)

    validation_results = pd.read_csv(
        validation_path
    )

    return test_report, validation_results


def format_brl(value):
    formatted = f"{value:,.2f}"

    formatted = (
        formatted.replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )

    return f"R$ {formatted}"


st.title("RetentionCloud")
st.caption(
    "Inteligência analítica para retenção "
    "de clientes no setor financeiro"
)

st.warning(
    "Prova de conceito retrospectiva. "
    "Os resultados não comprovam capacidade "
    "de prever cancelamentos futuros. "
    "As projeções financeiras são hipotéticas."
)



# ====================================
# NAVEGACAO
# ====================================

st.sidebar.title("RetentionCloud")

PAGES = {
    "overview": "Visão Geral",
    "simulator": "Simulador Financeiro",
    "explain": "Explicabilidade",
}

page = st.sidebar.radio(
    "Navegação",
    options=list(PAGES.keys()),
    format_func=lambda key: PAGES[key],
)

st.sidebar.divider()

st.sidebar.caption(
    "Portfólio de Data Science\n\n"
    "Prova de conceito retrospectiva"
)



try:
    report, model_comparison = load_reports()

except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(f"Erro ao carregar relatórios: {error}")
    st.stop()


metrics = report["metrics"]
campaign = report["campaign"]


# ====================================
# COMPONENTE REUTILIZAVEL DE KPI
# ====================================

def metric_card(label, value, description):
    with st.container(border=True):
        st.metric(
            label=label,
            value=value
        )
        st.caption(description)


if page == "overview":

    st.subheader("Desempenho do modelo")

    
    # KPIs principais
    kpi_cols = st.columns(4, gap="small")

    with kpi_cols[0]:
        metric_card(
            "Average Precision",
            f"{metrics['average_precision']:.2%}",
            "Teste independente"
        )

    with kpi_cols[1]:
        metric_card(
            "ROC-AUC",
            f"{metrics['roc_auc']:.2%}",
            "Capacidade de discriminacao"
        )

    with kpi_cols[2]:
        metric_card(
            "Brier Score",
            f"{metrics['brier']:.4f}",
            "Quanto menor, melhor"
        )

    with kpi_cols[3]:
        metric_card(
            "Clientes avaliados",
            f"{report['test_rows']:,}".replace(",", "."),
            "Conjunto de teste"
        )



    st.subheader("Validação × Teste")

    validation_row = model_comparison.loc[
        model_comparison["model"] == "LightGBM"
    ]

    if validation_row.empty:
        st.error(
            "LightGBM não encontrado no relatório."
        )
        st.stop()

    validation_row = validation_row.iloc[0]

    comparison = pd.DataFrame({
        "Amostra": ["Validação", "Teste"],
        "Average Precision": [
            validation_row["average_precision"],
            metrics["average_precision"],
        ],
        "ROC-AUC": [
            validation_row["roc_auc"],
            metrics["roc_auc"],
        ],
    })

    
    # ====================================
    # COMPARACAO VALIDACAO X TESTE
    # ====================================

    comparison_table = (
        comparison
        .set_index("Amostra")
        .T
    )

    # Queda medida em pontos percentuais
    comparison_table["Queda (p.p.)"] = (
        comparison_table["Validação"]
        - comparison_table["Teste"]
    ) * 100

    # Exibir tabela com os valores exatos
    st.dataframe(
        comparison_table.style.format({
            "Validação": "{:.4f}",
            "Teste": "{:.4f}",
            "Queda (p.p.)": "{:.2f}"
        }),
        use_container_width=True
    )

    
    # Preparar dados para o Altair
    # Nomes internos sem espacos ou pontuacao
    chart_data = (
        comparison_table
        .reset_index()
        .rename(columns={
            "index": "metrica",
            "Queda (p.p.)": "queda_pp"
        })
    )

    # Grafico de queda no desempenho
    chart = (
        alt.Chart(chart_data)
        .mark_bar(
            color="#0D9488",
            cornerRadiusEnd=5,
            size=28
        )
        .encode(
            x=alt.X(
                "queda_pp:Q",
                title="Queda no teste (pontos percentuais)",
                scale=alt.Scale(zero=True)
            ),
            y=alt.Y(
                "metrica:N",
                sort=[
                    "Average Precision",
                    "ROC-AUC"
                ],
                title=None
            ),
            tooltip=[
                alt.Tooltip(
                    "metrica:N",
                    title="Metrica"
                ),
                alt.Tooltip(
                    "Validação:Q",
                    title="Validacao",
                    format=".4f"
                ),
                alt.Tooltip(
                    "Teste:Q",
                    title="Teste",
                    format=".4f"
                ),
                alt.Tooltip(
                    "queda_pp:Q",
                    title="Queda (p.p.)",
                    format=".2f"
                )
            ]
        )
        .properties(height=180)
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.caption(
        "Diferença entre validação e teste. "
        "Resultados retrospectivos, sem "
        "validação temporal prospectiva."
    )



    st.subheader("Resultado final — Teste independente")

    st.caption(
        "Cenario congelado: margem de R$ 600, "
        "custo de R$ 30, eficacia de 15% "
        "e capacidade de 300 contatos. "
        "Estes indicadores nao mudam com "
        "o simulador abaixo."
    )

    
    # KPIs financeiros do teste
    financial_cols = st.columns(3, gap="small")

    with financial_cols[0]:
        metric_card(
            "Cancelamentos identificados",
            str(campaign["historical_churn"]),
            "Entre os clientes selecionados"
        )

    with financial_cols[1]:
        metric_card(
            "Ganho liquido esperado",
            format_brl(campaign["expected_net"]),
            "Simulacao hipotetica"
        )

    with financial_cols[2]:
        metric_card(
            "ROI hipotetico",
            f"{campaign['expected_roi_pct']:.2f}%",
            "Nao representa retorno realizado"
        )


    with st.expander("Metodologia e limitações"):
        st.markdown(
            """
            **Modelo:** LightGBM com 17 features.

            **Avaliação:** conjunto de teste
            independente, com 2.026 clientes.

            **Campanha:** seleção econômica de
            até 300 clientes de maior risco.

            **Premissas financeiras:**
            - Margem preservada: R$ 600
            - Custo por contato: R$ 30
            - Eficácia incremental assumida: 15%

            **Limitações:**
            - Disponibilidade temporal das
            features não comprovada.
            - Ausência de avaliação prospectiva.
            - Não existem dados de campanhas
            para medir retenção causal.
            - O ROI é uma simulação, não
            um resultado financeiro realizado.

            Esta tela apresenta resultados
            congelados; não ajusta o modelo
            com o conjunto de teste.
            """
        )



# ====================================
# SIMULADOR FINANCEIRO INTERATIVO
# ====================================

elif page == "simulator":

    st.subheader("Simulador Financeiro Interativo")

    st.caption(
        "Simulacao com os scores do LightGBM "
        "na VALIDACAO. Nenhum resultado financeiro "
        "representa lucro realizado."
    )


    @st.cache_data
    def load_validation_scores():
        path = (
            REPORTS_DIR / "validation_model_scores.csv"
        )

        return pd.read_csv(path)


    scores = load_validation_scores()

    assert scores["customer_id"].is_unique
    assert scores["probability_lightgbm"].between(0, 1).all()

    # Parametros ajustaveis
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        margin = st.number_input(
            "Margem por retencao (R$)",
            min_value=0.0,
            value=600.0,
            step=50.0
        )

    with c2:
        cost = st.number_input(
            "Custo por contato (R$)",
            min_value=0.0,
            value=30.0,
            step=5.0
        )

    with c3:
        effectiveness = st.slider(
            "Eficacia hipotetica (%)",
            min_value=0,
            max_value=100,
            value=15
        )

    with c4:
        capacity = st.slider(
            "Capacidade de contatos",
            min_value=0,
            max_value=len(scores),
            value=300
        )


    # ====================================
    # ANALISE DO PONTO DE EQUILIBRIO
    # ====================================

    maximum_expected_benefit = (
        (effectiveness / 100) * margin
    )

    if maximum_expected_benefit == 0:
        st.info(
            "Com as premissas atuais, o beneficio "
            "esperado de uma retencao e zero."
        )

    else:
        break_even_probability = (
            cost / maximum_expected_benefit
        )

        st.metric(
            "Risco minimo para compensar o custo",
            f"{break_even_probability:.2%}"
        )

        if break_even_probability >= 1:
            st.warning(
                "Campanha economicamente inviavel: "
                "mesmo um cliente com 100% de risco "
                "nao apresenta beneficio liquido "
                "esperado positivo."
            )

        else:
            st.caption(
                "Clientes com probabilidade acima "
                "desse limite apresentam beneficio "
                "esperado positivo nas premissas "
                "da simulacao."
            )


    
    # ====================================
    # POLITICA FINANCEIRA CENTRALIZADA
    # ====================================

    # Padronizar entrada para o modulo de negocio
    customers = scores[
        ["customer_id", "probability_lightgbm"]
    ].rename(
        columns={
            "probability_lightgbm": "churn_probability"
        }
    )

    # A mesma funcao validada pelos testes automatizados
    selected, summary = select_campaign(
        customers=customers,
        margin=float(margin),
        contact_cost=float(cost),
        effectiveness=effectiveness / 100.0,
        max_contacts=capacity,
    )

    contacts = summary["contacts"]
    net = summary["expected_net"]
    roi = summary["expected_roi_pct"]


    st.markdown("#### Resultado da simulação")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Contatos recomendados",
        contacts
    )

    r2.metric(
        "Ganho líquido esperado",
        format_brl(net)
    )

    r3.metric(
        "ROI hipotético",
        f"{roi:.2f}%"
        if roi is not None
        else "Não definido"
    )

    if contacts == 0:
        st.info(
            "Nenhum contato apresenta beneficio "
            "esperado positivo neste cenario."
        )

    st.caption(
        "Selecao Top-K economica. A taxa de sucesso "
        "e a margem sao premissas; nao existe "
        "estimativa causal validada de retencao."
    )


elif page == "explain":

    st.header("Explicabilidade do modelo")

    st.caption(
        "Analise das contribuicoes SHAP "
        "do LightGBM retrospectivo."
    )

    figures_dir = (
        BASE_DIR / "reports" / "figures"
    )

    st.subheader("Importancia global")

    st.markdown(
        "O grafico abaixo mostra como as "
        "variaveis contribuiram para as "
        "previsoes de 300 clientes do treino."
    )

    global_path = (
        figures_dir / "shap_beeswarm_readable.png"
    )

    if global_path.exists():
        st.image(
            str(global_path),
            caption="SHAP global - LightGBM",
            use_container_width=True,
        )
    else:
        st.warning("Grafico SHAP global nao encontrado.")

    st.divider()

    st.subheader("Explicacao individual")

    st.markdown(
        "Exemplo de um cliente do conjunto "
        "de treinamento, com probabilidade "
        "estimada de churn de 80,17%."
    )

    waterfall_path = (
        figures_dir / "shap_waterfall_readable.png"
    )

    if waterfall_path.exists():
        st.image(
            str(waterfall_path),
            caption="Contribuicoes SHAP individuais",
            use_container_width=True,
        )
    else:
        st.warning("Grafico waterfall nao encontrado.")

    st.info(
        "As explicacoes SHAP apresentam os valores "
        "originais das variaveis numericas. "
        "As contribuicoes sao expressas em log-odds "
        "e nao representam relacoes causais."
    )


    # ====================================
    # INFERENCIA INTERATIVA
    # ====================================

    st.divider()
    st.subheader("Explorar clientes de exemplo")

    st.caption(
        "Selecione um cliente do conjunto de treinamento "
        "para consultar o risco estimado pelo modelo salvo."
    )

    @st.cache_resource
    def load_demo_model():
        return joblib.load(
            BASE_DIR / "models" / "lightgbm_full_v1.joblib"
        )

    @st.cache_data
    def load_demo_customers():
        path = (
            BASE_DIR / "data" / "processed"
            / "splits" / "train.parquet"
        )

        train_data = duckdb.read_parquet(str(path)).df()

        # Amostra fixa para demonstracao
        return train_data.sample(
            n=min(100, len(train_data)),
            random_state=42
        ).copy()

    demo_model = load_demo_model()
    demo_customers = load_demo_customers()

    # Recuperar as features esperadas pelo pipeline
    feature_columns = list(
        demo_model.named_steps[
            "preprocessor"
        ].feature_names_in_
    )

    # Calcular scores sem treinar novamente
    demo_customers["risk"] = (
        demo_model.predict_proba(
            demo_customers[feature_columns]
        )[:, 1]
    )

    demo_customers = (
        demo_customers
        .sort_values(
            "risk",
            ascending=False
        )
        .reset_index(drop=True)
    )

    selected_index = st.selectbox(
        "Cliente para analise",
        options=range(len(demo_customers)),
        format_func=lambda i: (
            f"Exemplo {i + 1:03d} "
            f"| Risco: {demo_customers.iloc[i]['risk']:.2%}"
        )
    )

    selected_customer = demo_customers.iloc[
        [selected_index]
    ]

    customer_features = selected_customer[
        feature_columns
    ]

    risk = float(
        demo_model.predict_proba(
            customer_features
        )[0, 1]
    )

    st.metric(
        "Probabilidade estimada de churn",
        f"{risk:.2%}"
    )

    # Valores originais do cliente
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Transacoes",
        int(selected_customer["total_trans_ct"].iloc[0])
    )

    c2.metric(
        "Valor transacionado",
        f"{selected_customer['total_trans_amt'].iloc[0]:,.0f}"
    )

    c3.metric(
        "Saldo rotativo",
        f"{selected_customer['total_revolving_bal'].iloc[0]:,.0f}"
    )

    c4.metric(
        "Meses inativos",
        int(
            selected_customer[
                "months_inactive_12_mon"
            ].iloc[0]
        )
    )



    # ====================================
    # SHAP DINAMICO DO CLIENTE SELECIONADO
    # ====================================

    st.subheader("Por que o modelo atribuiu esse risco?")

    @st.cache_resource
    def load_demo_explainer():
        classifier = load_demo_model().named_steps[
            "classifier"
        ]

        return shap.TreeExplainer(
            classifier,
            model_output="raw"
        )

    # Aplicar exatamente o preprocessamento salvo
    preprocessor = demo_model.named_steps["preprocessor"]

    encoded = preprocessor.transform(customer_features)

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_df = pd.DataFrame(
        encoded,
        columns=preprocessor.get_feature_names_out(),
        index=customer_features.index
    )

    # Calcular SHAP apenas para o cliente selecionado
    explainer = load_demo_explainer()
    explanation = explainer(encoded_df)

    if np.asarray(explanation.values).ndim == 3:
        explanation = explanation[:, :, 1]

    # Nomes amigaveis
    labels = {
        "total_trans_ct": "Quantidade de transacoes",
        "total_trans_amt": "Valor total transacionado",
        "total_revolving_bal": "Saldo rotativo",
        "total_relationship_count": "Produtos com o banco",
        "total_ct_chng_q4_q1": "Variacao na quantidade de transacoes",
        "total_amt_chng_q4_q1": "Variacao no valor transacionado",
        "months_inactive_12_mon": "Meses inativos",
        "contacts_count_12_mon": "Contatos com o banco",
        "credit_limit": "Limite de credito",
        "avg_open_to_buy": "Credito disponivel",
        "avg_utilization_ratio": "Utilizacao do credito",
        "months_on_book": "Tempo como cliente (meses)",
        "dependent_count": "Numero de dependentes",
    }# Traducao das categorias
    category_labels = {
        "education_level": "Escolaridade",
        "marital_status": "Estado civil",
        "income_category": "Faixa de renda",
        "card_category": "Categoria do cartao",
    }

    category_values = {
        "Doctorate": "Doutorado",
        "Post-Graduate": "Pos-graduacao",
        "Graduate": "Graduacao",
        "High School": "Ensino medio",
        "College": "Ensino superior",
        "Uneducated": "Sem escolaridade formal",
        "Married": "Casado(a)",
        "Single": "Solteiro(a)",
        "Divorced": "Divorciado(a)",
        "Unknown": "Nao informado",
    }


    
    friendly_names = []
    display_values = encoded_df.iloc[0].to_numpy(
        dtype=object
    ).copy()

    for i, name in enumerate(encoded_df.columns):

        if name.startswith("numeric__"):
            original = name.split("__", 1)[1]

            friendly_names.append(
                labels.get(original, original)
            )

            # Mostrar valor original, nao padronizado
            display_values[i] = customer_features[
                original
            ].iloc[0]

        
        else:
            friendly_label = name

            for column, label in category_labels.items():
                prefix = f"categorical__{column}_"

                if name.startswith(prefix):
                    category = name[len(prefix):]

                    translated = category_values.get(
                        category,
                        category
                    )

                    friendly_label = (
                        f"{label}: {translated}"
                    )
                    break

            friendly_names.append(friendly_label)


    # Montar a explicacao individual
    individual = shap.Explanation(
        values=np.asarray(explanation.values)[0],
        base_values=float(
            np.asarray(
                explanation.base_values[0]
            ).item()
        ),
        data=encoded_df.iloc[0].to_numpy().tolist(),
        display_data=np.asarray(display_values),
        feature_names=friendly_names,
    )

    # Validar que as contribuicoes reproduzem
    # a mesma previsao do modelo
    raw_score = (
        float(np.asarray(individual.base_values).item())
        + float(np.asarray(individual.values).sum())
    )

    reconstructed_risk = 1 / (1 + np.exp(-raw_score))

    assert np.isclose(
        reconstructed_risk,
        risk,
        atol=1e-5
    ), "SHAP nao reproduziu a previsao."

    # Gerar waterfall atualizado
    shap.plots.waterfall(
        individual,
        max_display=12,
        show=False
    )

    fig = plt.gcf()

    st.pyplot(fig, clear_figure=False)
    plt.close(fig)



    # ====================================
    # RESUMO DOS FATORES SHAP
    # ====================================

    st.markdown("#### Principais fatores da previsão")

    factors = pd.DataFrame({
        "Fator": friendly_names,
        "Contribuicao": individual.values
    })

    # Fatores que mais elevaram o score
    positive_factors = (
        factors[factors["Contribuicao"] > 0]
        .nlargest(3, "Contribuicao")
        .copy()
    )

    # Fatores que mais reduziram o score
    negative_factors = (
        factors[factors["Contribuicao"] < 0]
        .nsmallest(3, "Contribuicao")
        .copy()
    )

    left, right = st.columns(2)

    with left:
        st.markdown("**🔺 Aumentaram o score**")

        if positive_factors.empty:
            st.caption("Nenhum fator positivo.")

        for _, factor in positive_factors.iterrows():
            st.write(f"**{factor['Fator']}**")
            st.caption(
                f"SHAP: {factor['Contribuicao']:+.2f}"
            )

    with right:
        st.markdown("**🔻 Reduziram o score**")

        if negative_factors.empty:
            st.caption("Nenhum fator negativo.")

        for _, factor in negative_factors.iterrows():
            st.write(f"**{factor['Fator']}**")
            st.caption(
                f"SHAP: {factor['Contribuicao']:+.2f}"
            )


    st.success(
        "Explicacao validada: o SHAP reproduziu "
        f"a previsao de {risk:.2%}."
    )

    st.caption(
        "As contribuicoes estao em log-odds. "
        "Elas descrevem o comportamento do modelo, "
        "nao relacoes causais."
    )

    st.caption(
    "Exemplos retirados do treinamento. "
    "Modelo congelado, sem novo treinamento. "
    "Demonstracao retrospectiva."
)




st.divider()

st.caption(
    "RetentionCloud | Data Science Portfolio "
    "| Demonstração retrospectiva"
)
