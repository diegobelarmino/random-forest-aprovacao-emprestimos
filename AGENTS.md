# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
emprestimo resumo
emprestimo treinar
emprestimo relatorio
emprestimo prever --idade 28 --genero female --escolaridade Bachelor \
  --renda 65000 --experiencia 4 --moradia RENT --valor-emprestimo 12000 \
  --finalidade EDUCATION --taxa-juros 11.5 --percentual-renda 0.18 \
  --historico-credito 4 --pontuacao-credito 680 --inadimplencia No
pytest
ruff check .
ruff format --check .
```

## Regras

- **Nunca reportar acurácia como métrica principal.** Com 22,22% de aprovados,
  rejeitar todos já acerta 77,78%. A métrica de seleção é o **F1 da classe
  aprovado (1)**; ROC-AUC, PR-AUC, revocação, especificidade e precisão devem
  acompanhar o relatório.
- **Usar as 13 variáveis preditoras** do enunciado (`PREDITORAS` em
  `src/emprestimo/dados.py`), sem descartar gênero ou escolaridade. Qualquer
  variável derivada nova precisa de justificativa e não pode usar o alvo.
- **O teste é sagrado:** `GridSearchCV` e qualquer escolha de hiperparâmetro,
  limiar ou feature rodam só no treino/validação cruzada. O holdout 80/20 é
  avaliado uma vez; o melhor limiar por F1 no teste é apenas diagnóstico.
- **Limiar 0,5 é padrão técnico**, não decisão de negócio. Não inventar custos
  de FN/FP sem o usuário definir; se definir, documentar no relatório.
- **A base é oficial e não é modificada** (`data/raw/credit_approval.csv`,
  SHA-256 `67cca604cd71cbd605014f721d078d20d44d726d625945591450733535f9868a`).
  Nenhum dado sintético novo entra no fluxo principal (a base já é SMOTENC).
- **Anomalias são mantidas e documentadas**, não removidas silenciosamente.
- **Nenhum número à mão no relatório:** tudo vem de `src/emprestimo/relatorio.py`
  a partir dos dados e do modelo; o relatório é regenerado pela CI.
- **A regra determinística importa:** `previous_loan_defaults_on_file = Yes`
  implica `loan_status = 0` em 100% da base (22.858 registros). O relatório deve
  continuar comparando o agregado com o subgrupo `No` (acurácia 84,95%,
  ROC-AUC 0,9313) e explicando que F1/PR-AUC não mudam por construção.
- **Fairness:** gênero e escolaridade são sensíveis; não afirmar que o modelo é
  "justo" apenas porque as taxas são próximas. Auditoria formal é limitação.
- **Mudança de comportamento exige teste.** O notebook e o relatório são
  executados pela CI; mantenha ambos executáveis.
- Se `GridSearchCV` for executado no Windows, `n_jobs=-1` paraleliza folds com
  joblib; o estimador base usa `n_jobs=1`. Evite aninhar paralelismo.

## Estrutura

```text
src/emprestimo/dados.py       leitura, validação, resumo, inadimplência, anomalias
src/emprestimo/perfil.py      balanceamento, correlações, taxas por categoria
src/emprestimo/features.py    ColumnTransformer one-hot, matriz X/y, linha
src/emprestimo/avaliacao.py   métricas da classe 1, matriz, limiares, subgrupos
src/emprestimo/modelo.py      split, criar_modelo, busca em grade, treino, importâncias
src/emprestimo/graficos.py    figuras Agg
src/emprestimo/persistencia.py modelo.joblib + model_card.json
src/emprestimo/relatorio.py   relatório e artefatos
src/emprestimo/cli.py         argparse
```

## Armadilhas conhecidas

- `class_weight='balanced'` desloca as probabilidades para cima; o limiar ótimo
  de F1 no teste fica em ~0,53. Não escolha limiar de negócio no teste.
- `loan_percent_income` é `loan_amnt / person_income` arredondado (diferença
  máxima 0,01); a importância fica dividida entre as três colunas.
- `previous_loan_defaults_on_file = Yes` tem uma única classe (0); ROC-AUC e
  precisão/F1 da classe 1 ficam `n/d` nesse subgrupo. `metricas` retorna NaN
  para AUC com classe única; não quebrar ao formatar (`_fixo`).
- A base tem 7 idades > 100 (máxima 144), 24 rendas > R$ 1 milhão e 873
  históricos de crédito maiores que `person_age - 18`. Não são erros de leitura;
  são artefatos do gerador sintético.
- `pandas` 3 pode emitir avisos de dtype `str`; use `.astype("string")` / listas
  explícitas e evite `select_dtypes(include="object")` sem necessidade.
- O caminho relativo padrão `data/raw/credit_approval.csv` exige executar a CLI
  a partir da raiz do repositório. Testes usam caminho absoluto via `conftest`.
