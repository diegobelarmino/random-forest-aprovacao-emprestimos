"""Perfil da base: balanceamento, distribuições por classe e taxas por grupo."""

from __future__ import annotations

import pandas as pd

from .dados import ALVO, CATEGORICAS, NUMERICAS


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe."""
    contagem = base[ALVO].value_counts().sort_index()
    total = len(base)
    return pd.DataFrame(
        {
            "classe": contagem.index,
            "registros": contagem.to_numpy(),
            "proporcao": (contagem / total).to_numpy(),
        }
    ).reset_index(drop=True)


def descritivas_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    """Média de cada numérica em cada classe, com a diferença relativa."""
    grupo = base.groupby(ALVO)[NUMERICAS].mean().reindex([0, 1])
    tabela = pd.DataFrame(
        {
            "media_rejeitado": grupo.loc[0].to_numpy(),
            "media_aprovado": grupo.loc[1].to_numpy(),
        },
        index=NUMERICAS,
    )
    tabela["diferenca_relativa"] = (tabela["media_aprovado"] - tabela["media_rejeitado"]) / tabela[
        "media_rejeitado"
    ]
    return tabela


def correlacoes(base: pd.DataFrame) -> pd.Series:
    """Correlação de Pearson de cada numérica com a aprovação."""
    colunas = NUMERICAS + [ALVO]
    return (
        base[colunas]
        .corr()[ALVO]
        .drop(ALVO)
        .sort_values(key=lambda serie: serie.abs(), ascending=False)
    )


def taxa_por(base: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Taxa de aprovação por categoria de uma coluna."""
    if coluna not in CATEGORICAS:
        raise ValueError(f"Coluna categórica desconhecida: {coluna}")
    grupo = base.groupby(coluna)[ALVO].agg(["count", "sum", "mean"])
    return grupo.rename(
        columns={"count": "registros", "sum": "aprovados", "mean": "taxa"}
    ).sort_values("taxa", ascending=False)


def taxas_categoricas(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Taxa de aprovação para todas as variáveis categóricas."""
    return {coluna: taxa_por(base, coluna) for coluna in CATEGORICAS}


def faixas_percentual_renda(base: pd.DataFrame) -> pd.DataFrame:
    """Taxa de aprovação por faixa de comprometimento da renda."""
    rotulos = ["até 5%", "5–10%", "10–15%", "15–20%", "20–30%", "acima de 30%"]
    limites = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 1.01]
    faixas = pd.cut(
        base["loan_percent_income"],
        bins=limites,
        labels=rotulos,
        right=False,
        include_lowest=True,
    )
    grupo = base.groupby(faixas, observed=False)[ALVO].agg(["count", "sum", "mean"])
    return (
        grupo.rename(columns={"count": "registros", "sum": "aprovados", "mean": "taxa"})
        .reindex(rotulos)
        .dropna()
    )
