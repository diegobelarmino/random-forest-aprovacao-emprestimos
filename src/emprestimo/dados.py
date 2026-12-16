"""Leitura e validação do dataset de aprovação de empréstimos.

O CSV do Kaggle (`taweilo/loan-approval-classification-data`) tem 45.000
registros, 13 variáveis preditoras e a variável-alvo `loan_status`
(0 = rejeitado, 1 = aprovado). O arquivo original não é alterado: a leitura
padroniza tipos, valida domínios e expõe funções de diagnóstico da qualidade.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ARQUIVO_PADRAO = "data/raw/credit_approval.csv"
ALVO = "loan_status"

NUMERICAS = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
]

CATEGORICAS = [
    "person_gender",
    "person_education",
    "person_home_ownership",
    "loan_intent",
    "previous_loan_defaults_on_file",
]

# Ordem original do CSV, sem a variável-alvo.
PREDITORAS = [
    "person_age",
    "person_gender",
    "person_education",
    "person_income",
    "person_emp_exp",
    "person_home_ownership",
    "loan_amnt",
    "loan_intent",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "previous_loan_defaults_on_file",
]

COLUNAS = PREDITORAS + [ALVO]

CATEGORIAS_VALIDAS: dict[str, set[str]] = {
    "person_gender": {"female", "male"},
    "person_education": {"Associate", "Bachelor", "Doctorate", "High School", "Master"},
    "person_home_ownership": {"MORTGAGE", "OTHER", "OWN", "RENT"},
    "loan_intent": {
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    },
    "previous_loan_defaults_on_file": {"No", "Yes"},
}

NOMES_CLASSE = {0: "rejeitado", 1: "aprovado"}

INTEIRAS = ["person_age", "cb_person_cred_hist_length"]


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _verificar_colunas(base: pd.DataFrame, colunas: list[str]) -> None:
    faltando = [coluna for coluna in colunas if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")


def _inteirizar(base: pd.DataFrame, coluna: str) -> None:
    serie = base[coluna]
    if serie.isna().any():
        return
    if (serie % 1 != 0).any():
        raise ErroDeDados(f"'{coluna}' precisa conter valores inteiros.")
    base[coluna] = serie.astype("int64")


def _validar_faixas(base: pd.DataFrame) -> None:
    if (base["person_age"] <= 0).any():
        raise ErroDeDados("'person_age' precisa ser positiva.")
    if (base["person_income"] <= 0).any():
        raise ErroDeDados("'person_income' precisa ser positiva.")
    if (base["loan_amnt"] <= 0).any():
        raise ErroDeDados("'loan_amnt' precisa ser positivo.")
    if (base["person_emp_exp"] < 0).any():
        raise ErroDeDados("'person_emp_exp' não pode ser negativa.")
    if (base["cb_person_cred_hist_length"] < 0).any():
        raise ErroDeDados("'cb_person_cred_hist_length' não pode ser negativo.")
    if not base["loan_int_rate"].between(0, 100).all():
        raise ErroDeDados("'loan_int_rate' precisa estar entre 0 e 100.")
    if not base["loan_percent_income"].between(0, 1).all():
        raise ErroDeDados("'loan_percent_income' precisa estar entre 0 e 1.")
    if not base["credit_score"].between(300, 850).all():
        raise ErroDeDados("'credit_score' precisa estar entre 300 e 850.")
    for coluna, categorias in CATEGORIAS_VALIDAS.items():
        invalidas = set(base[coluna].astype(str)) - categorias
        if invalidas:
            exemplos = ", ".join(sorted(invalidas))
            raise ErroDeDados(f"'{coluna}' tem categorias desconhecidas: {exemplos}.")


def validar(base: pd.DataFrame, *, exigir_alvo: bool = True) -> None:
    """Falha cedo em nulo, alvo inválido, faixa impossível ou categoria desconhecida."""
    colunas = PREDITORAS + ([ALVO] if exigir_alvo else [])
    _verificar_colunas(base, colunas)
    if base.empty:
        raise ErroDeDados("A base está vazia.")
    if base[colunas].isna().any().any():
        nulos = base[colunas].isna().sum()
        detalhes = ", ".join(f"{coluna}={int(qtd)}" for coluna, qtd in nulos.items() if qtd)
        raise ErroDeDados(f"A base tem valores nulos ({detalhes}).")
    if exigir_alvo:
        if not set(base[ALVO].unique()) <= {0, 1}:
            raise ErroDeDados("A coluna loan_status só pode ter 0 ou 1.")
        if len(base) < 100:
            raise ErroDeDados("Base pequena demais para treinar e avaliar.")
    _validar_faixas(base)


def carregar(caminho: str | Path = ARQUIVO_PADRAO) -> pd.DataFrame:
    """Lê, padroniza e valida o CSV de aprovação de empréstimos."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    _verificar_colunas(base, COLUNAS)
    base = base[COLUNAS].copy()

    for coluna in NUMERICAS:
        base[coluna] = pd.to_numeric(base[coluna], errors="coerce")
    for coluna in INTEIRAS:
        _inteirizar(base, coluna)
    for coluna in CATEGORICAS:
        base[coluna] = base[coluna].astype("string").str.strip()
        base[coluna] = base[coluna].astype(object)

    validar(base)
    return base.reset_index(drop=True)


def taxa_aprovacao(base: pd.DataFrame) -> float:
    """Proporção de empréstimos aprovados (loan_status = 1)."""
    return float(base[ALVO].mean())


def resumo(base: pd.DataFrame) -> dict[str, int | float]:
    """Números básicos da base para terminal e relatório."""
    return {
        "registros": int(len(base)),
        "colunas": int(len(COLUNAS)),
        "preditores": int(len(PREDITORAS)),
        "aprovados": int(base[ALVO].sum()),
        "rejeitados": int((base[ALVO] == 0).sum()),
        "taxa_aprovacao": taxa_aprovacao(base),
        "nulos": int(base[COLUNAS].isna().sum().sum()),
        "duplicados": int(base[COLUNAS].duplicated().sum()),
    }


def resumo_inadimplencia(base: pd.DataFrame) -> dict[str, int | float]:
    """Separa o grupo com e sem registro de inadimplência anterior.

    No dataset, todos os registros com `previous_loan_defaults_on_file = Yes`
    são rejeitados — uma regra determinística que domina as métricas globais.
    """
    por_grupo = base.groupby("previous_loan_defaults_on_file")[ALVO].agg(["count", "sum", "mean"])
    yes = por_grupo.loc["Yes"] if "Yes" in por_grupo.index else None
    no = por_grupo.loc["No"] if "No" in por_grupo.index else None
    return {
        "yes_total": int(yes["count"]) if yes is not None else 0,
        "yes_aprovados": int(yes["sum"]) if yes is not None else 0,
        "yes_taxa": float(yes["mean"]) if yes is not None else 0.0,
        "no_total": int(no["count"]) if no is not None else 0,
        "no_aprovados": int(no["sum"]) if no is not None else 0,
        "no_taxa": float(no["mean"]) if no is not None else 0.0,
    }


def anomalias(base: pd.DataFrame) -> dict[str, float]:
    """Contagem de inconsistências e outliers — diagnosticados, não removidos."""
    diferenca = (
        base["loan_percent_income"] - (base["loan_amnt"] / base["person_income"]).round(2)
    ).abs()
    return {
        "idade_acima_de_100": int((base["person_age"] > 100).sum()),
        "idade_maxima": int(base["person_age"].max()),
        "renda_acima_de_1_milhao": int((base["person_income"] > 1_000_000).sum()),
        "renda_maxima": float(base["person_income"].max()),
        "experiencia_incompativel": int((base["person_emp_exp"] > base["person_age"] - 14).sum()),
        "historico_incompativel": int(
            (base["cb_person_cred_hist_length"] > base["person_age"] - 18).sum()
        ),
        "percentual_renda_divergente": int((diferenca > 0.011).sum()),
        "maior_diferenca_percentual_renda": float(diferenca.max()),
    }
