

# RetentionCloud

### Análise de Churn Bancário com Machine Learning e Simulação Financeira

🌐 **[Acessar Dashboard Interativo](https://retentioncloud-ds.streamlit.app)**

📁 **[Código-fonte no GitHub](https://github.com/eduardalima5/RetentionCloud)**


O **RetentionCloud** é um projeto de Ciência de Dados que utiliza Machine Learning para analisar o risco de cancelamento de clientes bancários e simular estratégias de retenção financeiramente viáveis.

O objetivo é ir além da previsão de churn, conectando **análise preditiva, explicabilidade e tomada de decisão de negócio** em um dashboard interativo.

## Tecnologias

`Python` · `SQL` · `DuckDB` · `Pandas` · `Scikit-learn` · `LightGBM` · `SHAP` · `Streamlit` · `Pytest`

## Metodologia

O projeto foi desenvolvido em quatro etapas:

1. **Preparação dos dados:** limpeza, validação e engenharia de características com SQL e DuckDB.
2. **Modelagem:** comparação entre Regressão Logística e LightGBM, com avaliação em conjuntos separados de treinamento, validação e teste.
3. **Explicabilidade:** utilização de SHAP para identificar os principais fatores associados às previsões.
4. **Análise financeira:** desenvolvimento de uma política de priorização de clientes baseada em benefício econômico esperado.

### Desempenho do modelo

O LightGBM apresentou os seguintes resultados no conjunto de teste, composto por 2.026 clientes:

| Métrica | Resultado |
|---|---:|
| Average Precision | **0,9563** |
| ROC-AUC | **0,9903** |
| Brier Score | 0,0262 |


### Robustez e limitações do modelo

Foram realizados experimentos de ablação para investigar
a influência das variáveis no desempenho preditivo.

![Resultados da análise de ablação](reports/figures/ablation_ap.png)

A remoção das variáveis de atividade recente reduziu
a Average Precision de **0,9672 para 0,4495**.

Esse resultado evidencia a forte dependência do modelo
em relação às informações comportamentais e reforça
a necessidade de validação temporal antes de qualquer
aplicação preditiva real.


## Análise financeira: da previsão à decisão

Um modelo pode identificar clientes com maior risco de churn, mas isso não significa que todos devam receber uma ação de retenção. Cada contato possui um custo e a equipe dispõe de uma capacidade limitada.

Para transformar as probabilidades estimadas em decisões operacionais, foi implementado um **simulador de benefício líquido esperado**.

A lógica considera quatro parâmetros:

- **Probabilidade de churn:** estimada pelo LightGBM para cada cliente.
- **Eficácia da campanha:** percentual hipotético de cancelamentos que poderiam ser evitados.
- **Margem de contribuição:** valor financeiro associado à retenção incremental de um cliente.
- **Custo de contato:** despesa estimada para realizar a intervenção.

O benefício líquido esperado de cada contato é calculado por:

**Benefício esperado = (Probabilidade de churn × Eficácia × Margem) − Custo de contato**

O sistema ordena os clientes pelo maior benefício líquido esperado e recomenda apenas aqueles com resultado positivo, respeitando a capacidade máxima de contatos definida pelo usuário.

### Exemplo de simulação

Considerando margem de R$ 600, custo de R$ 30 por contato, eficácia hipotética de 15% e capacidade de 300 contatos:

| Indicador | Resultado |
|---|---:|
| Contatos recomendados | 300 |
| Cancelamentos históricos identificados | 281 |
| Benefício líquido esperado | **R$ 14.974,98** |
| ROI hipotético | **166,39%** |

Os valores correspondem à simulação no conjunto de teste. O dashboard permite explorar outros cenários utilizando os dados de validação.

**Limitações:** os resultados são retrospectivos e existe risco de vazamento temporal nas variáveis transacionais. A eficácia da campanha é uma premissa, não um efeito causal medido. Portanto, o ROI apresentado é hipotético e não representa retorno financeiro realizado.

## Dashboard interativo

O aplicativo foi desenvolvido com Streamlit e possui três páginas:

- **Visão Geral:** métricas de desempenho e comparação de modelos.
- **Simulador Financeiro:** análise de cenários com diferentes custos, margens, eficácias e capacidades de atendimento.
- **Explicabilidade:** análise SHAP global e individual, permitindo entender os fatores que influenciam as previsões.

![Explicabilidade global com SHAP](reports/figures/shap_beeswarm_readable.png)


## Estrutura do projeto

```text
RetentionCloud/
├── app/                    # Dashboard Streamlit
├── data/
│   ├── raw/                # Dados originais
│   ├── interim/            # Dados tratados
│   └── processed/          # Features e divisões
├── models/                 # Metadados e modelo local
├── reports/
│   └── figures/            # Métricas e gráficos
├── sql/                    # Limpeza e engenharia de features
├── src/retentioncloud/
│   ├── business/           # Simulação financeira
│   ├── data/               # Pipeline de dados
│   ├── explain/            # Explicabilidade SHAP
│   └── modeling/           # Treinamento e avaliação
├── tests/                  # Testes automatizados
├── .github/workflows/      # Integração contínua
├── pyproject.toml          # Dependências
└── README.md
```


## Como executar

**Requisito:** Python 3.12.

No terminal, dentro da pasta do projeto, execute:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Para executar os testes financeiros, que utilizam dados sintéticos:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_business_policy.py -v
```

Com os artefatos de dados e o modelo treinado disponíveis localmente, inicie o dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```


**Demonstração:** o repositório inclui o modelo LightGBM treinado, probabilidades de validação com identificadores fictícios e perfis sintéticos para a explicabilidade.

A aplicação pode ser executada sem baixar o dataset original. Para reproduzir o treinamento e os experimentos completos, é necessário obter a base BankChurners e gerar os dados processados.


## Qualidade do projeto

O RetentionCloud possui **12 testes automatizados** que verificam integridade dos dados, regras financeiras e inferência do modelo. Também conta com configuração de GitHub Actions para executar testes financeiros a cada atualização do repositório.

**Base de dados:** BankChurners — Kaggle.
