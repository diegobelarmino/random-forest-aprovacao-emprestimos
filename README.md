# Classificação de aprovação de empréstimos com Random Forest

[![CI](https://github.com/diegobelarmino/random-forest-aprovacao-emprestimos/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/random-forest-aprovacao-emprestimos/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Resolução completa do desafio de **classificação de aprovação de empréstimos com
Random Forest** da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-random-forest?module_slug=desafio-random-forest),
usando o [Loan Approval Classification Dataset](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data/data)
do Kaggle (`taweilo`): 45.000 registros, 13 variáveis preditoras e a variável-alvo
`loan_status` (1 = aprovado, 0 = rejeitado).

O projeto vai além do mínimo: validação de qualidade, EDA narrada, pipeline sem
vazamento, busca de hiperparâmetros com validação cruzada estratificada,
avaliação única em holdout, análise de limiar, interpretabilidade por impureza e
permutação, análise de subgrupos, relatório gerado por código e notebook executável.

📄 **Relatório completo:** [`reports/relatorio.md`](reports/relatorio.md)

## Resultados

| Métrica | Valor |
| --- | --- |
| Base | 45.000 registros (36.000 treino / 9.000 teste), 13 preditoras + alvo |
| Taxa de aprovados | 22,22% (10.000 aprovados / 35.000 rejeitados) |
| Modelo | Random Forest com 200 árvores; profundidade sem limite; mínimo de 1 por folha; `max_features=0,50`; `class_weight='balanced'` |
| F1 da classe aprovado (validação cruzada 5-fold) | 0,8369 ± 0,0049 |
| F1 da classe aprovado (teste, limiar 0,50) | **0,8386** |
| Acurácia (teste) | **92,63%** |
| Acurácia balanceada (teste) | 90,30% |
| Revocação / especificidade (teste) | 86,10% / 94,50% |
| Precisão da classe aprovado (teste) | 81,73% |
| ROC-AUC / PR-AUC (teste) | **0,9764** / 0,9338 |
| Matriz de confusão (teste) | TP=1.722 · FP=385 · TN=6.615 · FN=278 |
| Baseline "rejeitar todos" | acurácia 77,78%, F1 0,0000 |

### O achado que muda a leitura

O dataset é sintético (gerado com SMOTENC a partir do Credit Risk dataset) e tem
uma regra determinística: **os 22.858 registros (50,80%) com
`previous_loan_defaults_on_file = Yes` são todos rejeitados**. O Random Forest
aprende essa regra e acerta 100% desse grupo no teste.

Isso infla as métricas globais. No subconjunto sem inadimplência anterior
(`No`), a acurácia cai para 84,95% e o ROC-AUC para 0,9313. F1 (0,8386) e
PR-AUC (0,9338) permanecem iguais aos globais porque todos os aprovados estão no
grupo `No` e o grupo `Yes` contribui apenas com verdadeiros negativos.

Outro ponto de atenção: `loan_percent_income` é essencialmente
`loan_amnt / person_income` arredondado (diferença máxima de 0,01), então três
colunas carregam informação redundante. As correlações positivas entre taxa de
juros/comprometimento e `loan_status = 1` são contraintuitivas para crédito real —
mais um indício de que a base sintética não deve ser lida como causalidade.

## O que foi feito

- **Dados e qualidade:** leitura sem alterar o CSV, padronização de tipos,
  validação de domínios, checagem de nulos e duplicatas (zero), diagnóstico de
  anomalias mantidas de propósito (7 idades > 100, máxima 144; 24 rendas > R$ 1
  milhão; 873 históricos de crédito incompatíveis com a idade).
- **Análise exploratória:** balanceamento, correlação das 8 numéricas com o alvo,
  médias por classe, taxas de aprovação por categoria das 5 categóricas e por
  faixa de comprometimento da renda (4 figuras de EDA + 4 de modelo).
- **Pré-processamento:** 8 numéricas passam direto (árvore não precisa de
  padronização); 5 categóricas viram one-hot com a primeira categoria como
  referência, totalizando 22 colunas. Nenhuma das 13 preditoras é descartada.
- **Validação:** split estratificado 80/20 (`random_state=42`), `GridSearchCV`
  com `StratifiedKFold(5)` no treino, 36 combinações e 200 árvores, otimizando
  **F1 da classe aprovado** (minoria). O teste só é usado na avaliação final.
- **Avaliação:** acurácia, acurácia balanceada, precisão, revocação,
  especificidade, F1, ROC-AUC, PR-AUC, matriz de confusão, curvas ROC/PR e
  tabela de trade-off de limiares. O baseline "rejeitar todos" evidencia que
  acurácia sozinha engana.
- **Interpretabilidade:** importância por impureza (treino) e por permutação no
  teste (ROC-AUC), agrupada nas 13 variáveis originais. Destaques por permutação:
  `previous_loan_defaults_on_file` (0,2995), `loan_int_rate` (0,0405),
  `loan_percent_income` (0,0373), `person_home_ownership` (0,0282) e
  `person_income` (0,0263); `person_gender` e `person_education` ficam perto de
  zero.
- **Subgrupos e fairness:** desempenho separado por inadimplência anterior e por
  gênero. `person_gender` tem pouco sinal e as taxas por gênero são próximas,
  mas não há auditoria formal de impacto adverso — ponto explicitado nas
  limitações.
- **Relatório e reprodutibilidade:** `reports/relatorio.md` gerado por código,
  8 figuras, CSVs de busca/importâncias/limiares/grupos, `metricas.json`, CLI,
  persistência com `model_card.json`, 89 testes, CI em Python 3.10–3.13 e
  notebook executável.

## Como rodar

Requer Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -e ".[dev,notebook]"

emprestimo resumo
emprestimo treinar
emprestimo relatorio
pytest
ruff check .
ruff format --check .
```

Exemplo de predição (requer `emprestimo treinar` antes para gerar `models/`):

```bash
emprestimo prever --idade 28 --genero female --escolaridade Bachelor \
  --renda 65000 --experiencia 4 --moradia RENT --valor-emprestimo 12000 \
  --finalidade EDUCATION --taxa-juros 11.5 --percentual-renda 0.18 \
  --historico-credito 4 --pontuacao-credito 680 --inadimplencia No
```

Executar o notebook do zero:

```bash
jupyter nbconvert --to notebook --execute notebooks/desafio.ipynb \
  --output notebooks/desafio-executado.ipynb --ExecutePreprocessor.timeout=900
```

`emprestimo relatorio` leva alguns minutos porque roda a busca completa de 36
combinações com validação cruzada 5-fold (180 treinos de 200 árvores).

## Estrutura

```text
random-forest-aprovacao-emprestimos/
├── .github/
│   ├── workflows/ci.yml        lint, testes, notebook e geração do relatório
│   └── dependabot.yml
├── data/
│   ├── raw/credit_approval.csv dataset oficial (não modificado)
│   └── README.md               origem, licença e hash
├── notebooks/
│   └── desafio.ipynb           passo a passo executado pela CI
├── reports/
│   ├── relatorio.md            relatório completo gerado por código
│   ├── metricas.json           métricas, configuração e subgrupos
│   ├── busca_hiperparametros.csv
│   ├── importancias.csv        importância por permutação
│   ├── importancias_impureza.csv
│   ├── limiares.csv
│   ├── metricas_por_grupo.csv
│   └── figuras/                8 PNGs
├── src/emprestimo/
│   ├── dados.py                leitura, validação, resumo, anomalias
│   ├── perfil.py               balanceamento, correlações, taxas por grupo
│   ├── features.py             pré-processador, matriz X/y, linha de predição
│   ├── avaliacao.py            métricas, limiares, matriz e subgrupos
│   ├── modelo.py               split, GridSearchCV, treino, importâncias
│   ├── graficos.py             8 figuras (backend Agg)
│   ├── persistencia.py         modelo.joblib + model_card.json
│   ├── relatorio.py            relatório Markdown e artefatos
│   └── cli.py                  emprestimo resumo|treinar|relatorio|prever
├── tests/                      89 testes
├── AGENTS.md
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

## Decisões de método

- **13 preditoras obrigatórias:** todas entram no pipeline, inclusive gênero e
  escolaridade, com a ressalva de fairness no relatório.
- **F1 da classe 1 como critério de seleção:** é a minoria (22,22%); acurácia
  premiaria o modelo que só rejeita.
- **`class_weight='balanced'` testado na grade:** venceu com folga pequena de F1
  e melhorou a revocação da classe aprovado.
- **Sem SMOTE/rebalanceamento sintético:** a base já é sintética (SMOTENC) e o
  teste precisa refletir a prevalência original; pesos de classe são suficientes.
- **Sem remover outliers:** árvores são robustas a eles; removê-los exigiria
  critérios arbitrários e esconderia artefatos do gerador.
- **Sem padronização:** Random Forest compara pontos de corte; escala não altera
  a árvore.
- **Limiar 0,50:** mantido para consistência com a busca; a tabela e a curva de
  limiares mostram o trade-off, e o melhor limiar por F1 no teste (0,53) é
  reportado apenas como diagnóstico. Em produção, o limiar deve vir dos custos
  de FN (negar crédito a bom pagador) e FP (aprovar risco).
- **Importância por permutação:** evita o viés da impureza para variáveis
  contínuas e mostra contribuição preditiva real no teste.

## Limitações

- Base sintética (SMOTENC) e sem validação temporal/externa: os números não
  devem ser generalizados para crédito real.
- A regra `previous_loan_defaults_on_file = Yes` domina as métricas globais.
- `loan_percent_income` é redundante com `loan_amnt / person_income`.
- `loan_int_rate` pode não estar disponível antes da decisão em um fluxo real.
- Gênero e escolaridade exigem auditoria jurídica/de fairness antes de uso
  produtivo.
- O limiar 0,5 não tem custo de negócio associado.
- Próximos passos: validar temporalmente, calibrar probabilidades, comparar com
  boosting/regressão logística, testar estabilidade e usar SHAP para decisões
  individuais.

## Licença

MIT — veja [`LICENSE`](LICENSE).
