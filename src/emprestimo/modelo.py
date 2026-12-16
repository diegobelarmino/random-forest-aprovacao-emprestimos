"""Random Forest: divisão, busca de hiperparâmetros, treino e interpretabilidade."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .avaliacao import metricas
from .dados import ALVO
from .features import construir_pipeline, matriz, nomes_das_features

SEMENTE = 42
FOLDS = 5
FRACAO_TESTE = 0.2
N_ESTIMADORES = 200

PROFUNDIDADES: tuple[int | None, ...] = (None, 12, 24)
FOLHAS_MINIMAS = (1, 5, 10)
MAX_FEATURES: tuple[str | float, ...] = ("sqrt", 0.5)
PESOS_CLASSE: tuple[str | None, ...] = (None, "balanced")

# Parâmetros vencedores da busca em grade deste dataset; usados como padrão
# em treinos rápidos e nos testes.
PARAMETROS_PADRAO: dict[str, object] = {
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": 0.5,
    "class_weight": "balanced",
}


@dataclass(frozen=True)
class Resultado:
    """Modelo escolhido e suas métricas no conjunto de teste."""

    max_depth: int | None
    min_samples_leaf: int
    max_features: str | float
    class_weight: str | None
    n_estimators: int
    limiar: float
    acuracia: float
    acuracia_balanceada: float
    precisao: float
    revocacao: float
    especificidade: float
    f1: float
    roc_auc: float
    pr_auc: float
    tp: int
    fp: int
    tn: int
    fn: int


@dataclass(frozen=True)
class Busca:
    """Melhor combinação encontrada pela validação cruzada."""

    melhor_max_depth: int | None
    melhor_min_samples_leaf: int
    melhor_max_features: str | float
    melhor_class_weight: str | None
    f1_cv: float
    desvio_f1_cv: float
    tabela: pd.DataFrame

    @property
    def parametros(self) -> dict[str, object]:
        return {
            "max_depth": self.melhor_max_depth,
            "min_samples_leaf": self.melhor_min_samples_leaf,
            "max_features": self.melhor_max_features,
            "class_weight": self.melhor_class_weight,
        }


def grade_padrao() -> dict[str, list[object]]:
    """Grade completa de busca (36 combinações)."""
    return {
        "modelo__max_depth": list(PROFUNDIDADES),
        "modelo__min_samples_leaf": list(FOLHAS_MINIMAS),
        "modelo__max_features": list(MAX_FEATURES),
        "modelo__class_weight": list(PESOS_CLASSE),
    }


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado: preserva a proporção de aprovados nos dois conjuntos."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    treino, teste = train_test_split(
        base,
        test_size=fracao_teste,
        random_state=semente,
        stratify=base[ALVO],
    )
    return treino.sort_index(), teste.sort_index()


def criar_modelo(
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: str | float = 0.5,
    class_weight: str | None = "balanced",
    n_estimators: int = N_ESTIMADORES,
    semente: int = SEMENTE,
) -> Pipeline:
    """Pipeline de pré-processamento + Random Forest."""
    if n_estimators <= 0:
        raise ValueError("n_estimators precisa ser positivo.")
    if min_samples_leaf <= 0:
        raise ValueError("min_samples_leaf precisa ser positivo.")
    if max_depth is not None and max_depth <= 0:
        raise ValueError("max_depth precisa ser positivo ou None.")
    floresta = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=semente,
        n_jobs=1,
    )
    return construir_pipeline(floresta)


def buscar_hiperparametros(
    base: pd.DataFrame,
    grade: dict[str, list[object]] | None = None,
    folds: int = FOLDS,
    semente: int = SEMENTE,
    n_jobs: int = -1,
    n_estimators: int = N_ESTIMADORES,
) -> Busca:
    """GridSearchCV com validação cruzada estratificada otimizando F1 (classe 1).

    A escolha por F1 da classe aprovado (minoria) evita que o modelo seja
    premiado apenas por acertar a classe majoritária (rejeitado).
    """
    if folds < 2:
        raise ValueError("A validação cruzada precisa de pelo menos 2 folds.")
    X, y = matriz(base)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=semente)
    grade_final = grade or grade_padrao()
    modelo_base = criar_modelo(n_estimators=n_estimators, semente=semente)
    busca = GridSearchCV(
        modelo_base,
        grade_final,
        scoring="f1",
        cv=cv,
        n_jobs=n_jobs,
        refit=False,
        error_score="raise",
    )
    busca.fit(X, y)

    cv_resultados = busca.cv_results_
    params = cv_resultados["params"]
    tabela = pd.DataFrame(
        {
            "profundidade": [
                p.get("modelo__max_depth", PARAMETROS_PADRAO["max_depth"]) for p in params
            ],
            "folhas_minimas": [
                p.get("modelo__min_samples_leaf", PARAMETROS_PADRAO["min_samples_leaf"])
                for p in params
            ],
            "max_features": [
                p.get("modelo__max_features", PARAMETROS_PADRAO["max_features"]) for p in params
            ],
            "peso_classes": [
                p.get("modelo__class_weight", PARAMETROS_PADRAO["class_weight"]) for p in params
            ],
            "f1_cv": cv_resultados["mean_test_score"],
            "desvio": cv_resultados["std_test_score"],
            "posicao": cv_resultados["rank_test_score"],
            "tempo_medio_treino_s": cv_resultados["mean_fit_time"],
        }
    ).sort_values(["posicao", "f1_cv"], ascending=[True, False])
    tabela = tabela.reset_index(drop=True)

    melhor = busca.best_params_
    melhor_indice = int(busca.best_index_)
    return Busca(
        melhor_max_depth=melhor.get("modelo__max_depth", PARAMETROS_PADRAO["max_depth"]),
        melhor_min_samples_leaf=int(
            melhor.get("modelo__min_samples_leaf", PARAMETROS_PADRAO["min_samples_leaf"])
        ),
        melhor_max_features=melhor.get("modelo__max_features", PARAMETROS_PADRAO["max_features"]),
        melhor_class_weight=melhor.get("modelo__class_weight", PARAMETROS_PADRAO["class_weight"]),
        f1_cv=float(busca.best_score_),
        desvio_f1_cv=float(cv_resultados["std_test_score"][melhor_indice]),
        tabela=tabela,
    )


def treinar_final(
    base: pd.DataFrame,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: str | float = 0.5,
    class_weight: str | None = "balanced",
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
    n_estimators: int = N_ESTIMADORES,
) -> tuple[Pipeline, Resultado]:
    """Treina no conjunto de treino e avalia uma única vez no teste (limiar 0,5)."""
    treino, teste = dividir(base, fracao_teste=fracao_teste, semente=semente)
    X_treino, y_treino = matriz(treino)
    X_teste, y_teste = matriz(teste)

    modelo = criar_modelo(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        n_estimators=n_estimators,
        semente=semente,
    )
    modelo.fit(X_treino, y_treino)
    probabilidade = modelo.predict_proba(X_teste)[:, 1]
    avaliacao = metricas(y_teste, probabilidade, 0.5)

    return modelo, Resultado(
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        class_weight=class_weight,
        n_estimators=int(n_estimators),
        limiar=avaliacao["limiar"],
        acuracia=avaliacao["acuracia"],
        acuracia_balanceada=avaliacao["acuracia_balanceada"],
        precisao=avaliacao["precisao"],
        revocacao=avaliacao["revocacao"],
        especificidade=avaliacao["especificidade"],
        f1=avaliacao["f1"],
        roc_auc=avaliacao["roc_auc"],
        pr_auc=avaliacao["pr_auc"],
        tp=int(avaliacao["tp"]),
        fp=int(avaliacao["fp"]),
        tn=int(avaliacao["tn"]),
        fn=int(avaliacao["fn"]),
    )


def importancia_impureza(modelo: Pipeline) -> pd.Series:
    """Importância por redução de impureza (calculada no treino)."""
    preprocessador = modelo.named_steps["preprocessamento"]
    floresta = modelo.named_steps["modelo"]
    valores = floresta.feature_importances_
    return pd.Series(
        valores,
        index=nomes_das_features(preprocessador),
        name="importancia",
    ).sort_values(ascending=False)


def importancia_permutacao(
    modelo: Pipeline,
    X_teste: pd.DataFrame,
    y_teste: pd.Series | np.ndarray,
    scoring: str = "roc_auc",
    n_repeats: int = 5,
    semente: int = SEMENTE,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Importância por permutação agrupada nas 13 variáveis originais.

    Diferente da impureza, mede a queda de desempenho no teste ao embaralhar
    cada coluna original — e é robusta à redundância entre dummies.
    """
    if n_repeats <= 0:
        raise ValueError("n_repeats precisa ser positivo.")
    resultado = permutation_importance(
        modelo,
        X_teste,
        y_teste,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=semente,
        n_jobs=n_jobs,
    )
    tabela = pd.DataFrame(
        {
            "importancia": resultado.importances_mean,
            "desvio": resultado.importances_std,
        },
        index=list(X_teste.columns),
    )
    return tabela.sort_values("importancia", ascending=False)
