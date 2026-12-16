# Classificação de aprovação de empréstimos com Random Forest

Modelo de classificação binária para prever `loan_status` (1 = empréstimo aprovado, 0 = rejeitado) no [Loan Approval Classification Dataset](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data/data), com 45.000 registros e as 13 variáveis preditoras exigidas pelo desafio. Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-random-forest?module_slug=desafio-random-forest).

## Resumo executivo

| Item | Resultado |
| --- | --- |
| Base | 45.000 registros (36.000 treino / 9.000 teste), 13 preditoras + alvo |
| Taxa de aprovação | 22,22% (10.000 aprovados / 35.000 rejeitados) |
| Random Forest escolhido | 200 árvores; profundidade sem limite; mínimo de 1 por folha; max_features 0,50; peso balanced |
| F1 da classe aprovado (validação cruzada 5-fold) | 0,8369 ± 0,0049 |
| F1 da classe aprovado (teste, limiar 0,50) | **0,8386** |
| Acurácia (teste) | 92,63% |
| Acurácia balanceada (teste) | 90,30% |
| Revocação / especificidade (teste) | 86,10% / 94,50% |
| Precisão da classe aprovado (teste) | 81,73% |
| ROC-AUC / PR-AUC (teste) | 0,9764 / 0,9338 |
| Matriz de confusão (teste) | TP=1.722 · FP=385 · TN=6.615 · FN=278 |
| Baseline 'rejeitar todos' | acurácia 77,78%, F1 0,0000, revocação 0,00% |

> **Achado que muda a leitura:** o dataset é sintético (gerado com SMOTENC a partir do Credit Risk dataset) e tem uma regra determinística: 22.858 registros (50,80%) com `previous_loan_defaults_on_file = Yes` e 0 deles aprovados. O modelo aprende essa regra; todos os 4.595 registros `Yes` do teste têm classe real rejeitado e o modelo rejeita corretamente 100,00% deles. Por isso as métricas globais são infladas pela regra: no subconjunto sem inadimplência anterior (`No`), a acurácia cai para 84,95% e o ROC-AUC para 0,9313; F1 (0,8386) e PR-AUC (0,9338) não mudam, porque todos os aprovados estão nesse grupo e o grupo `Yes` só acrescenta verdadeiros negativos. Além disso, `loan_percent_income` é essencialmente `loan_amnt / person_income` arredondado (diferença máxima de 0,01), então parte da informação está duplicada em duas colunas.

## 1. Dados e qualidade

| Item | Valor |
| --- | --- |
| Arquivo | `data/raw/credit_approval.csv` |
| Dimensões | 45.000 × 14 colunas |
| Valores ausentes | 0 |
| Duplicatas | 0 |
| Classes | rejeitado (0): 35.000 (77,78%); aprovado (1): 10.000 (22,22%) |
| Inadimplência anterior (`Yes` / `No`) | 22.858 (50,80%, taxa de aprovação 0,00%) / 22.142 (49,20%, taxa de aprovação 45,16%) |
| Idade acima de 100 anos | 7 registros (máxima: 144 anos) |
| Renda anual acima de R$ 1 milhão | 24 registros (máxima: R$ 7.200.766,00) |
| Experiência profissional > idade − 14 | 0 |
| Histórico de crédito > idade − 18 | 873 registros |
| `loan_percent_income` divergente de `loan_amnt / person_income` | 0 registros (maior diferença: 0,01 pontos) |

A limpeza foi mínima e documentada: não há nulos nem duplicatas; tipos foram padronizados (`person_age` e `cb_person_cred_hist_length` viraram inteiros) e domínios foram validados. As anomalias foram **mantidas**: o Random Forest é robusto a outliers por usar cortes e removê-las exigiria critérios arbitrários. Elas são sinal de que a base é sintética e devem entrar nas limitações, não no descarte silencioso.

## 2. Análise exploratória

A classe positiva é minoria (22,22% de aprovados). Por isso a acurácia bruta engana: rejeitar todos já acerta 77,78%. As figuras `figuras/01_balanceamento.png` e `figuras/02_distribuicoes_por_classe.png` mostram o desequilíbrio e as distribuições das principais numéricas.

### 2.1 Numéricas: correlação com aprovação e médias por classe

| Variável | Correlação com loan_status |
| --- | --- |
| loan_percent_income | 0,3849 |
| loan_int_rate | 0,3320 |
| person_income | -0,1358 |
| loan_amnt | 0,1077 |
| person_age | -0,0215 |
| person_emp_exp | -0,0205 |
| cb_person_cred_hist_length | -0,0149 |
| credit_score | -0,0076 |

| Variável | Média rejeitado | Média aprovado | Diferença relativa |
| --- | --- | --- | --- |
| person_age | 27,83 | 27,52 | -1,12% |
| person_income | 86.157,04 | 59.886,10 | -30,49% |
| person_emp_exp | 5,48 | 5,18 | -5,45% |
| loan_amnt | 9.219,58 | 10.855,69 | 17,75% |
| loan_int_rate | 10,48 | 12,86 | 22,70% |
| loan_percent_income | 0,12 | 0,20 | 66,30% |
| cb_person_cred_hist_length | 5,90 | 5,76 | -2,35% |
| credit_score | 632,81 | 631,89 | -0,15% |

As maiores correlações positivas são `loan_percent_income` e `loan_int_rate`. `loan_percent_income` é derivada de `loan_amnt / person_income`, então `loan_amnt`, `person_income` e `loan_percent_income` carregam parte da mesma informação. As associações positivas entre taxa de juros/comprometimento e `loan_status = 1` são contraintuitivas para uma leitura de crédito — outro indício de que o dataset sintético não reproduz causalidade de aprovação. As demais numéricas têm correlação linear fraca.

### 2.2 Categóricas: taxa de aprovação por grupo

| Variável | Categoria | Registros | Aprovados | Taxa |
| --- | --- | --- | --- | --- |
| `person_gender` | female | 20.159 | 4.485 | 22,25% |
| `person_gender` | male | 24.841 | 5.515 | 22,20% |
| `person_education` | Doctorate | 621 | 142 | 22,87% |
| `person_education` | Bachelor | 13.399 | 3.018 | 22,52% |
| `person_education` | High School | 11.972 | 2.671 | 22,31% |
| `person_education` | Associate | 12.028 | 2.650 | 22,03% |
| `person_education` | Master | 6.980 | 1.519 | 21,76% |
| `person_home_ownership` | OTHER | 117 | 39 | 33,33% |
| `person_home_ownership` | RENT | 23.443 | 7.595 | 32,40% |
| `person_home_ownership` | MORTGAGE | 18.489 | 2.144 | 11,60% |
| `person_home_ownership` | OWN | 2.951 | 222 | 7,52% |
| `loan_intent` | DEBTCONSOLIDATION | 7.145 | 2.163 | 30,27% |
| `loan_intent` | MEDICAL | 8.548 | 2.378 | 27,82% |
| `loan_intent` | HOMEIMPROVEMENT | 4.783 | 1.258 | 26,30% |
| `loan_intent` | PERSONAL | 7.552 | 1.521 | 20,14% |
| `loan_intent` | EDUCATION | 9.153 | 1.552 | 16,96% |
| `loan_intent` | VENTURE | 7.819 | 1.128 | 14,43% |
| `previous_loan_defaults_on_file` | No | 22.142 | 10.000 | 45,16% |
| `previous_loan_defaults_on_file` | Yes | 22.858 | 0 | 0,00% |

O grupo `previous_loan_defaults_on_file = Yes` tem taxa de aprovação 0,00%; `No` tem 45,16%. É a separação mais forte da base e será a primeira divisão aprendida pela floresta. A figura `figuras/03_taxas_por_categoria.png` resume as taxas por categoria e por faixa de comprometimento da renda.

### 2.3 Comprometimento da renda

| Faixa de loan_percent_income | Registros | Taxa de aprovação |
| --- | --- | --- |
| até 5% | 4.724 | 10,08% |
| 5–10% | 11.721 | 12,52% |
| 10–15% | 10.665 | 14,77% |
| 15–20% | 7.484 | 19,49% |
| 20–30% | 7.606 | 39,28% |
| acima de 30% | 2.800 | 72,64% |

Na menor faixa (até 5%), a taxa é 10,08%; na maior (acima de 30%), é 72,64%. A relação não é monotônica em toda a extensão, mas o comprometimento da renda concentra o sinal numérico mais forte (correlação 0,3849).

## 3. Preparação e metodologia

- **Preditores:** as 13 variáveis do enunciado — 8 numéricas e 5 categóricas. Nenhuma variável foi descartada; `person_gender` e `person_education` entram por exigência do desafio, embora tenham pouco sinal.
- **Pré-processamento:** numéricas passam direto (árvore não precisa de padronização); categóricas viram one-hot com a primeira categoria como referência e `handle_unknown='ignore'`. Total: 22 colunas de entrada.
- **Sem vazamento:** `loan_percent_income` já vem no CSV, não foi recalculada; o alvo nunca entra em X; o conjunto de teste não participa da busca.
- **Divisão:** holdout estratificado 80% treino / 20% teste (`random_state=42`). A validação cruzada é 5-fold estratificada dentro do treino.
- **Busca de hiperparâmetros:** `GridSearchCV` com 36 combinações, 200 árvores por floresta, otimizando **F1 da classe aprovado** (a minoria). Grade: `max_depth ∈ {None, 12, 24}`, `min_samples_leaf ∈ {1, 5, 10}`, `max_features ∈ {'sqrt', 0.5}`, `class_weight ∈ {None, 'balanced'}`.
- **Métrica de seleção:** F1 da classe 1 evita premiar o modelo apenas por acertar rejeitados. Também são reportados acurácia, acurácia balanceada, precisão, revocação, especificidade, ROC-AUC e PR-AUC.
- **Avaliação final:** uma única passada no teste, limiar 0,5. A tabela de limiares e o melhor limiar por F1 no teste são diagnóstico, não critério de escolha do modelo — em produção o limiar depende de custos de negócio.
- **Interpretabilidade:** importância por impureza (treino) e por permutação (ROC-AUC no teste), esta última agrupada nas 13 colunas originais.
- **Baseline:** política de rejeitar todos, para dimensionar o ganho real.

## 4. Seleção do modelo (validação cruzada)

| Posição | Profundidade | Folhas mín. | max_features | Peso | F1 CV | Desvio | Tempo médio (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | sem limite | 1 | 0,50 | balanced | 0,8369 | 0,0049 | 17,48 |
| 2 | 24 | 1 | 0,50 | balanced | 0,8362 | 0,0045 | 15,16 |
| 3 | sem limite | 1 | sqrt | balanced | 0,8334 | 0,0068 | 10,17 |
| 4 | sem limite | 1 | 0,50 | sem peso | 0,8325 | 0,0071 | 17,32 |
| 5 | 24 | 1 | sqrt | balanced | 0,8312 | 0,0056 | 10,68 |
| 6 | 24 | 1 | 0,50 | sem peso | 0,8309 | 0,0065 | 16,23 |
| 7 | sem limite | 1 | sqrt | sem peso | 0,8287 | 0,0068 | 9,36 |
| 8 | sem limite | 5 | 0,50 | sem peso | 0,8277 | 0,0041 | 17,18 |
| 9 | 24 | 5 | 0,50 | sem peso | 0,8273 | 0,0039 | 15,31 |
| 10 | 24 | 1 | sqrt | sem peso | 0,8272 | 0,0050 | 9,18 |

Melhor combinação: profundidade sem limite, mínimo de 1 por folha, `max_features=0,50`, `class_weight=balanced`. F1 de validação cruzada: **0,8369 ± 0,0049** (36 candidatos; tabela completa em `reports/busca_hiperparametros.csv`).

A busca mostrou que `max_features=0.5` e `class_weight='balanced'` ajudam o F1 da classe aprovado; profundidade irrestrita (ou 24) e `min_samples_leaf=1` dominam porque a base tem 36.000 exemplos de treino e o ensemble controla a variância. O desvio entre folds é pequeno, mas a diferença entre os primeiros colocados também é pequena — não há razão para tratar o vencedor como único modelo viável.

## 5. Avaliação final no conjunto de teste

| Métrica | Random Forest (teste, limiar 0,50) | Baseline: rejeitar todos |
| --- | --- | --- |
| Acurácia | 92,63% | 77,78% |
| Acurácia balanceada | 90,30% | 50,00% |
| Precisão (classe aprovado) | 81,73% | 0,00% |
| Revocação (classe aprovado) | 86,10% | 0,00% |
| Especificidade (classe rejeitado) | 94,50% | 100,00% |
| F1 (classe aprovado) | 0,8386 | 0,0000 |
| ROC-AUC | 0,9764 | 0,5000 |
| PR-AUC | 0,9338 | 0,2222 |

| Real \ Previsto | Rejeitado (0) | Aprovado (1) | Total real |
| --- | --- | --- | --- |
| Rejeitado (0) | TN = 6.615 | FP = 385 | 7.000 |
| Aprovado (1) | FN = 278 | TP = 1.722 | 2.000 |

O modelo acerta 92,63% dos 9.000 casos do teste e reconhece 86,10% dos aprovados, com precisão de 81,73%. A acurácia supera o baseline em 14,86 pontos percentuais, mas o ganho relevante é no F1: o baseline tem F1 zero porque nunca aprova ninguém. Os erros são 278 falsos negativos (aprovados rejeitados) e 385 falsos positivos (rejeitados aprovados).

### 5.1 Curvas e trade-off de limiar

As curvas ROC e precisão-revocação estão em `figuras/05_curvas_roc_pr.png` e a matriz de confusão em `figuras/06_matriz_confusao.png`. O limiar que maximiza F1 neste teste é 0,53 (F1 0,8433, revocação 85,00%, precisão 83,66%), apenas como diagnóstico descritivo; o modelo avaliado usa 0,50 de forma consistente com a validação cruzada. A figura `figuras/07_metricas_por_limiar.png` mostra o trade-off completo.

| Limiar | Revocação | Especificidade | Precisão | F1 | Aprovações previstas |
| --- | --- | --- | --- | --- | --- |
| 0,30 | 94,45% | 86,57% | 66,77% | 0,7824 | 31,43% |
| 0,40 | 90,85% | 91,24% | 74,77% | 0,8203 | 27,00% |
| 0,50 | 86,10% | 94,50% | 81,73% | 0,8386 | 23,41% |
| 0,60 | 80,85% | 96,63% | 87,26% | 0,8393 | 20,59% |
| 0,70 | 74,15% | 98,19% | 92,11% | 0,8216 | 17,89% |

## 6. Interpretação do modelo

### 6.1 Importância das variáveis

| Feature codificada | Importância por impureza |
| --- | --- |
| cat__previous_loan_defaults_on_file_Yes | 0,4146 |
| num__loan_int_rate | 0,1384 |
| num__loan_percent_income | 0,1110 |
| num__person_income | 0,1019 |
| num__credit_score | 0,0458 |
| num__loan_amnt | 0,0374 |
| cat__person_home_ownership_RENT | 0,0290 |
| num__person_age | 0,0220 |
| num__person_emp_exp | 0,0195 |
| num__cb_person_cred_hist_length | 0,0185 |

| Variável original | Queda média no ROC-AUC | Desvio |
| --- | --- | --- |
| previous_loan_defaults_on_file | 0,2995 | 0,0046 |
| loan_int_rate | 0,0405 | 0,0009 |
| loan_percent_income | 0,0373 | 0,0004 |
| person_home_ownership | 0,0282 | 0,0012 |
| person_income | 0,0263 | 0,0005 |
| loan_intent | 0,0101 | 0,0006 |
| credit_score | 0,0030 | 0,0004 |
| loan_amnt | 0,0026 | 0,0002 |
| person_age | 0,0009 | 0,0002 |
| cb_person_cred_hist_length | 0,0004 | 0,0001 |
| person_emp_exp | 0,0004 | 0,0002 |
| person_education | 0,0001 | 0,0001 |
| person_gender | 0,0000 | 0,0001 |

A figura `figuras/08_importancias.png` compara as duas visões. Na impureza, `previous_loan_defaults_on_file` aparece no topo; na permutação, as variáveis que mais derrubam o ROC-AUC ao serem embaralhadas são: `previous_loan_defaults_on_file` (0,2995), `loan_int_rate` (0,0405), `loan_percent_income` (0,0373), `person_home_ownership` (0,0282). A importância por impureza é calculada no treino e favorece variáveis contínuas com muitos cortes; a permutação mede contribuição preditiva no teste e é mais adequada para concluir. A redundância entre `loan_amnt`, `person_income` e `loan_percent_income` divide importância entre elas, mas não invalida a conclusão de que o histórico de inadimplência domina.

### 6.2 O que o modelo aprendeu além da regra

| Grupo | Registros | Taxa real | Revocação | Especificidade | Precisão | F1 | Acurácia | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No | 4.405 | 45,40% | 86,10% | 83,99% | 81,73% | 0,8386 | 0,8495 | 0,9313 |
| Yes | 4.595 | 0,00% | 0,00% | 100,00% | 0,00% | 0,0000 | 1,0000 | n/d |

O grupo `Yes` tem apenas rejeitados, então ROC-AUC, precisão, revocação e F1 da classe aprovado não são definidos (`n/d`); a floresta rejeita todos e acerta a classe local. Já no grupo `No`, onde há as duas classes, a acurácia cai para 84,95% e o ROC-AUC para 0,9313; F1 (0,8386) e PR-AUC (0,9338) permanecem iguais aos globais porque todos os aprovados estão no grupo `No` e o grupo `Yes` contribui apenas com verdadeiros negativos. Essa comparação é a leitura honesta do que o Random Forest agrega: a regra de inadimplência já resolve metade da base; o modelo ordena o restante usando taxa de juros, comprometimento da renda, renda e algumas categóricas.

### 6.3 Gênero e fairness

| Gênero | Registros | Taxa real | Revocação | Especificidade | Precisão | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| female | 3.945 | 21,65% | 85,13% | 94,18% | 80,15% | 0,8257 | 0,9753 |
| male | 5.055 | 22,67% | 86,82% | 94,76% | 82,92% | 0,8483 | 0,9773 |

As taxas reais de aprovação por gênero são próximas e `person_gender` tem importância baixa, mas isso não é um teste de justiça: a base é sintética, não há interseccionalidade nem análise de impacto adverso, e usar gênero como preditor em crédito é juridicamente sensível. O modelo atende ao enunciado, não a um parecer regulatório.

## 7. Limitações e recomendações

- **Dados sintéticos:** o Kaggle informa que o dataset foi gerado com SMOTENC a partir do Credit Risk dataset. Relações como idade de 144 anos, renda de milhões e associações contraintuitivas entre juros e aprovação são artefatos. Os números não devem ser generalizados para crédito real.
- **Validação única:** um único split aleatório estratificado; não há validação temporal nem externa. Em produção, treine no passado e teste no futuro, com monitoramento de drift.
- **Regra determinística:** `previous_loan_defaults_on_file = Yes` implica rejeição em 100% da base. O modelo pode estar apenas memorizando uma política do gerador, não um efeito causal.
- **Redundância:** `loan_percent_income` é `loan_amnt / person_income` arredondado; manter as duas colunas atende ao enunciado, mas a importância fica dividida e há multicolinearidade.
- **Vazamento potencial em produção:** `loan_int_rate` pode ser definida durante a análise de crédito, depois da decisão; se não estiver disponível no momento da triagem, o modelo não pode usá-la. O mesmo vale para qualquer variável preenchida somente após a decisão.
- **Limiar 0,5 não é decisão de negócio:** sem custos de FN (negar crédito a quem pagaria) e FP (aprovar risco), o limiar é apenas um padrão técnico. Calibre probabilidades (Platt/isotônica) e escolha o limiar por custo ou capacidade operacional.
- **Fairness:** incluir gênero e escolaridade pode gerar discriminação; exige auditoria jurídica e de impacto. O enunciado pede as 13 variáveis, mas um modelo de produção deve justificar cada preditor.
- **Próximos passos:** comparar com baselines lineares e boosting, calibração de probabilidades, validação temporal, teste de estabilidade e explicabilidade local (SHAP) para decisões individuais.

## 8. Reprodutibilidade

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,notebook]"
emprestimo resumo
emprestimo treinar
emprestimo relatorio
emprestimo prever --idade 28 --genero female --escolaridade Bachelor --renda 65000 --experiencia 4 --moradia RENT --valor-emprestimo 12000 --finalidade EDUCATION --taxa-juros 11.5 --percentual-renda 0.18 --historico-credito 4 --pontuacao-credito 680 --inadimplencia No
pytest
ruff check .
```

Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, `reports/busca_hiperparametros.csv`, `reports/importancias.csv`, `reports/importancias_impureza.csv`, `reports/limiares.csv`, `reports/metricas_por_grupo.csv` e `reports/figuras/` (8 PNGs). O modelo treinado é salvo em `models/` por `emprestimo treinar`.

## 9. Conclusão

O Random Forest com 13 variáveis atinge F1 0,8386 e ROC-AUC 0,9764 no teste, bem acima do baseline de rejeitar todos (acurácia 77,78%, F1 0,0000; o modelo acrescenta 14,86 pontos percentuais de acurácia). O resultado deve ser lido em camadas: a regra de inadimplência anterior explica metade da base e infla as métricas globais; no grupo sem inadimplência, a acurácia cai para 84,95% e o ROC-AUC para 0,9313. Como exercício de classificação no dataset do desafio, o pipeline está completo, reprodutível e honesto sobre o que aprendeu; como modelo de crédito real, ainda precisa de dados não sintéticos, validação temporal, auditoria de fairness e limiar baseado em custo.

## Figuras

### balanceamento

![balanceamento](figuras/01_balanceamento.png)

### distribuicoes

![distribuicoes](figuras/02_distribuicoes_por_classe.png)

### categorias

![categorias](figuras/03_taxas_por_categoria.png)

### correlacoes

![correlacoes](figuras/04_correlacao_alvo.png)

### curvas

![curvas](figuras/05_curvas_roc_pr.png)

### matriz

![matriz](figuras/06_matriz_confusao.png)

### limiares

![limiares](figuras/07_metricas_por_limiar.png)

### importancias

![importancias](figuras/08_importancias.png)
