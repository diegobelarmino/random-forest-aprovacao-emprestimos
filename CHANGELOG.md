# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [0.1.0] - 2026-12-16

### Adicionado

- Leitura e validação do Loan Approval Classification Dataset (45.000 registros,
  14 colunas, 13 preditoras): padronização de tipos, checagem de nulos,
  duplicatas, faixas e categorias, além de resumo de inadimplência e anomalias.
- Análise exploratória com balanceamento, correlações com `loan_status`, médias
  por classe, taxas por categoria e por faixa de comprometimento da renda.
- Pipeline de Random Forest com one-hot das 5 categóricas (22 colunas de
  entrada) e sem padronização desnecessária das numéricas.
- `GridSearchCV` com `StratifiedKFold(5)` no treino: 36 combinações de
  `max_depth`, `min_samples_leaf`, `max_features` e `class_weight`, otimizando
  F1 da classe aprovado (200 árvores). Melhor configuração: profundidade sem
  limite, folhas mínimas 1, `max_features=0.5`, `class_weight='balanced'`.
- Avaliação única em holdout estratificado 80/20: acurácia 92,63%, F1 0,8386,
  ROC-AUC 0,9764, PR-AUC 0,9338, revocação 86,10%, especificidade 94,50% e
  precisão 81,73%; baseline "rejeitar todos" com acurácia 77,78% e F1 zero.
- Análise de trade-off de limiares, melhor limiar por F1 diagnóstico (0,53) e
  comparação com o baseline.
- Interpretabilidade por importância de impureza e por permutação agrupada nas
  13 variáveis originais; análise de subgrupos por inadimplência anterior (regra
  determinística `Yes` → rejeitado em 22.858 registros) e por gênero.
- Relatório Markdown gerado por código (`reports/relatorio.md`), 8 figuras,
  `metricas.json`, CSVs de busca, importâncias, limiares e grupos.
- CLI `emprestimo resumo | treinar | relatorio | prever` e persistência em
  `models/` com `model_card.json`.
- 89 testes automatizados, lint/formatação com Ruff, CI em Python 3.10–3.13 e
  notebook executável (`notebooks/desafio.ipynb`).
- Documentação de origem, hash e caráter sintético (SMOTENC) do dataset em
  `data/README.md`, README principal e `AGENTS.md`.

[0.1.0]: https://github.com/diegobelarmino/random-forest-aprovacao-emprestimos/releases/tag/v0.1.0
