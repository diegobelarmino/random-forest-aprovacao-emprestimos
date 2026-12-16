"""Persistência do Random Forest treinado e do model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .dados import PREDITORAS
from .modelo import Resultado

PASTA_PADRAO = "models"


def _serializavel(valor: object) -> object:
    if isinstance(valor, (str, int, float, bool)) or valor is None:
        return valor
    return str(valor)


def salvar_modelo(
    modelo: Pipeline,
    resultado: Resultado,
    pasta: str | Path = PASTA_PADRAO,
) -> tuple[Path, Path]:
    """Grava o pipeline em joblib e os metadados em JSON."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo, compress=3)

    card = {
        "algoritmo": "RandomForestClassifier",
        "parametros": {
            "n_estimators": resultado.n_estimators,
            "max_depth": _serializavel(resultado.max_depth),
            "min_samples_leaf": resultado.min_samples_leaf,
            "max_features": _serializavel(resultado.max_features),
            "class_weight": _serializavel(resultado.class_weight),
        },
        "preditores": PREDITORAS,
        "limiar": resultado.limiar,
        "metricas_teste": {
            "acuracia": resultado.acuracia,
            "acuracia_balanceada": resultado.acuracia_balanceada,
            "precisao": resultado.precisao,
            "revocacao": resultado.revocacao,
            "especificidade": resultado.especificidade,
            "f1": resultado.f1,
            "roc_auc": resultado.roc_auc,
            "pr_auc": resultado.pr_auc,
            "tp": resultado.tp,
            "fp": resultado.fp,
            "tn": resultado.tn,
            "fn": resultado.fn,
        },
        "aviso": (
            "Modelo treinado no dataset público de aprovação de empréstimos "
            "(45.000 registros, 22,2% aprovados). Inclui gênero e escolaridade entre as "
            "13 preditoras exigidas pelo desafio; uso em produção exige auditoria de "
            "fairness, validação temporal e definição de limiar por custo de negócio. "
            "O limiar salvo é 0,5."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path = PASTA_PADRAO) -> tuple[Pipeline, dict]:
    """Carrega pipeline e model card, falhando cedo se algo estiver ausente."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(
            f"Modelo ou model card ausente em {origem}; rode 'emprestimo treinar'."
        )
    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, Pipeline):
        raise TypeError("O arquivo não contém um Pipeline.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
