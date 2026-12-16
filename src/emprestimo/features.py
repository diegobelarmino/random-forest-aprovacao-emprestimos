"""Pré-processamento e matriz de entrada do Random Forest.

As 13 variáveis preditoras são usadas exatamente como disponibilizadas. As
numéricas passam direto (árvores comparam pontos de corte e não precisam de
padronização); as cinco categóricas viram one-hot, com a primeira categoria
como referência. O alvo fica de fora de X.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .dados import ALVO, CATEGORICAS, NUMERICAS, PREDITORAS, validar


def construir_preprocessador() -> ColumnTransformer:
    """Numéricas passam direto; categóricas viram one-hot sem colinearidade."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERICAS),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAS,
            ),
        ],
        verbose_feature_names_out=True,
    )


def construir_pipeline(modelo) -> Pipeline:
    """Pré-processamento + classificador."""
    return Pipeline(steps=[("preprocessamento", construir_preprocessador()), ("modelo", modelo)])


def matriz(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """X com as 13 preditoras na ordem original e y com loan_status."""
    return base[PREDITORAS].copy(), base[ALVO].copy()


def nomes_das_features(preprocessador: ColumnTransformer) -> list[str]:
    """Nomes das colunas depois do one-hot."""
    return list(preprocessador.get_feature_names_out())


def montar_linha(dados: Mapping[str, object]) -> pd.DataFrame:
    """Monta e valida uma linha de entrada para predição interativa."""
    faltando = [coluna for coluna in PREDITORAS if coluna not in dados]
    if faltando:
        raise ValueError(f"Variáveis ausentes: {', '.join(faltando)}")

    linha = pd.DataFrame([{coluna: dados[coluna] for coluna in PREDITORAS}])
    for coluna in NUMERICAS:
        linha[coluna] = pd.to_numeric(linha[coluna], errors="coerce")
    for coluna in ("person_age", "cb_person_cred_hist_length"):
        if linha[coluna].notna().all() and (linha[coluna] % 1 == 0).all():
            linha[coluna] = linha[coluna].astype("int64")
    for coluna in CATEGORICAS:
        if linha[coluna].notna().all():
            linha[coluna] = linha[coluna].astype(str).str.strip()
    validar(linha, exigir_alvo=False)
    return linha[PREDITORAS]
