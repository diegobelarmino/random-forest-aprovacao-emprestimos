"""Métricas de classificação com foco na classe positiva (aprovado = 1).

Com 22,2% de aprovados, a acurácia sozinha esconde o desempenho: um modelo que
rejeita todo mundo já acerta 77,8%. Por isso o relatório usa revocação
(quantos aprovados foram reconhecidos), especificidade (quantos rejeitados
foram reconhecidos), precisão, F1 da classe aprovado, acurácia balanceada,
ROC-AUC e PR-AUC.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def _converter(
    y_real: Sequence[int], probabilidade: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    if real.ndim != 1 or prob.ndim != 1 or real.shape != prob.shape:
        raise ValueError("Real e probabilidade precisam ter o mesmo tamanho.")
    if len(real) == 0:
        raise ValueError("A avaliação precisa de pelo menos um exemplo.")
    if not np.isin(real, [0, 1]).all():
        raise ValueError("A variável real só pode conter 0 e 1.")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("As probabilidades precisam estar entre 0 e 1.")
    return real, prob


def metricas(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiar: float = 0.5,
) -> dict[str, float]:
    """Métricas completas da classe aprovado (1) no limiar informado."""
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar precisa estar entre 0 e 1.")
    real, prob = _converter(y_real, probabilidade)
    previsto = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(real, previsto, labels=[0, 1]).ravel()

    revocacao = float(tp / (tp + fn)) if tp + fn else 0.0
    especificidade = float(tn / (tn + fp)) if tn + fp else 0.0
    precisao = float(tp / (tp + fp)) if tp + fp else 0.0
    f1 = float(2 * precisao * revocacao / (precisao + revocacao)) if precisao + revocacao else 0.0
    acuracia = float((tp + tn) / len(real))

    if len(np.unique(real)) == 2:
        roc_auc = float(roc_auc_score(real, prob))
        pr_auc = float(average_precision_score(real, prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "limiar": float(limiar),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "revocacao": revocacao,
        "especificidade": especificidade,
        "precisao": precisao,
        "f1": f1,
        "acuracia": acuracia,
        "acuracia_balanceada": float((revocacao + especificidade) / 2),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def matriz(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiar: float = 0.5,
) -> np.ndarray:
    """Matriz de confusão no formato [[tn, fp], [fn, tp]]."""
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar precisa estar entre 0 e 1.")
    real, prob = _converter(y_real, probabilidade)
    previsto = (prob >= limiar).astype(int)
    return confusion_matrix(real, previsto, labels=[0, 1])


def baseline_maioria(y_real: Sequence[int]) -> dict[str, float]:
    """Política de rejeitar todo mundo (classe majoritária = 0).

    Serve de piso: acurácia alta, F1 zero e nenhuma aprovação reconhecida.
    """
    real = np.asarray(y_real, dtype=int)
    return metricas(real, np.zeros(len(real), dtype=float), 0.5)


def tabela_limiares(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiares: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Revocação, especificidade, precisão, F1 e taxa de aprovação por limiar."""
    if limiares is None:
        limiares = [round(float(valor), 2) for valor in np.arange(0.05, 0.96, 0.05)]
    real, prob = _converter(y_real, probabilidade)
    linhas = []
    for limiar in limiares:
        base = metricas(real, prob, limiar)
        linhas.append(
            {
                "limiar": float(limiar),
                "revocacao": base["revocacao"],
                "especificidade": base["especificidade"],
                "precisao": base["precisao"],
                "f1": base["f1"],
                "acuracia": base["acuracia"],
                "taxa_aprovados_prevista": float((prob >= limiar).mean()),
            }
        )
    return pd.DataFrame(linhas)


def melhor_limiar_por_f1(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
) -> dict[str, float]:
    """Melhor limiar na grade de 0,01 em 0,01 segundo F1 da classe aprovado.

    É um diagnóstico descritivo do trade-off; não deve ser ajustado no teste
    para escolher o modelo. Em produção o limiar depende de custos de negócio.
    """
    grade = np.round(np.arange(0.05, 0.951, 0.01), 2)
    tabela = tabela_limiares(y_real, probabilidade, limiares=grade)
    melhor = tabela.loc[tabela["f1"].idxmax()]
    return {
        "limiar": float(melhor["limiar"]),
        "f1": float(melhor["f1"]),
        "revocacao": float(melhor["revocacao"]),
        "especificidade": float(melhor["especificidade"]),
        "precisao": float(melhor["precisao"]),
        "acuracia": float(melhor["acuracia"]),
    }


def metricas_por_grupo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    grupos: Sequence[object],
    limiar: float = 0.5,
) -> pd.DataFrame:
    """Métricas por subgrupo, tratando grupos de classe única (AUC = NaN)."""
    real, prob = _converter(y_real, probabilidade)
    if len(grupos) != len(real):
        raise ValueError("Grupos e y_real precisam ter o mesmo tamanho.")
    linhas = []
    for grupo in sorted(pd.unique(np.asarray(grupos, dtype=object)), key=str):
        mascara = np.asarray(grupos, dtype=object) == grupo
        base = metricas(real[mascara], prob[mascara], limiar)
        linhas.append(
            {
                "grupo": str(grupo),
                "registros": int(mascara.sum()),
                "taxa_real_aprovacao": float(real[mascara].mean()),
                "revocacao": base["revocacao"],
                "especificidade": base["especificidade"],
                "precisao": base["precisao"],
                "f1": base["f1"],
                "acuracia": base["acuracia"],
                "acuracia_balanceada": base["acuracia_balanceada"],
                "roc_auc": base["roc_auc"],
                "pr_auc": base["pr_auc"],
            }
        )
    return pd.DataFrame(linhas)
