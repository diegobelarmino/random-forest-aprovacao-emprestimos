# Dataset

`raw/credit_approval.csv` é o dataset público **Loan Approval Classification
Dataset** (Kaggle, `taweilo/loan-approval-classification-data`), com 45.000
registros e 14 colunas: 13 variáveis preditoras e a variável-alvo
`loan_status` (0 = rejeitado, 1 = aprovado).

- Fonte: https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data/data
- SHA-256 do arquivo versionado: `67cca604cd71cbd605014f721d078d20d44d726d625945591450733535f9868a`
- 35.000 registros rejeitados (77,78%) e 10.000 aprovados (22,22%).
- Sem valores ausentes e sem duplicatas.

O arquivo não é modificado pelo projeto. Toda limpeza, validação e
transformação acontece em memória no pacote `emprestimo`.
