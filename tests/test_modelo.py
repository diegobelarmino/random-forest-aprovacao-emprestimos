import pytest

from emprestimo.dados import PREDITORAS
from emprestimo.features import matriz
from emprestimo.modelo import (
    PARAMETROS_PADRAO,
    Resultado,
    buscar_hiperparametros,
    criar_modelo,
    dividir,
    grade_padrao,
    importancia_impureza,
    importancia_permutacao,
    treinar_final,
)

GRADE_MINIMA = {
    "modelo__max_depth": [None, 5],
    "modelo__min_samples_leaf": [2],
    "modelo__max_features": ["sqrt"],
    "modelo__class_weight": ["balanced"],
}


class TestDivisao:
    def test_estratificada(self, base_pequena):
        treino, teste = dividir(base_pequena, fracao_teste=0.25)
        assert len(treino) + len(teste) == len(base_pequena)
        assert abs(treino["loan_status"].mean() - teste["loan_status"].mean()) < 0.02

    def test_reprodutivel(self, base_pequena):
        a, _ = dividir(base_pequena, semente=7)
        b, _ = dividir(base_pequena, semente=7)
        assert a.index.tolist() == b.index.tolist()

    @pytest.mark.parametrize("fracao", [0, 1, -0.2, 2])
    def test_fracao_invalida(self, base_pequena, fracao):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            dividir(base_pequena, fracao_teste=fracao)


class TestModelo:
    def test_criar_modelo(self):
        modelo = criar_modelo(
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            n_estimators=10,
        )
        floresta = modelo.named_steps["modelo"]
        assert floresta.max_depth == 8
        assert floresta.min_samples_leaf == 5
        assert floresta.max_features == "sqrt"
        assert floresta.class_weight == "balanced"
        assert floresta.n_estimators == 10

    @pytest.mark.parametrize(
        "kwargs",
        [{"n_estimators": 0}, {"min_samples_leaf": 0}, {"max_depth": 0}],
    )
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            criar_modelo(**kwargs)

    def test_grade_padrao_tem_36_combinacoes(self):
        grade = grade_padrao()
        total = 1
        for valores in grade.values():
            total *= len(valores)
        assert total == 36
        assert set(PARAMETROS_PADRAO) == {
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "class_weight",
        }

    def test_busca_em_grade_pequena(self, base_pequena):
        busca = buscar_hiperparametros(
            base_pequena,
            grade=GRADE_MINIMA,
            folds=2,
            n_estimators=8,
            n_jobs=1,
        )
        assert len(busca.tabela) == 2
        assert busca.melhor_max_depth in (None, 5)
        assert busca.melhor_min_samples_leaf == 2
        assert busca.melhor_max_features == "sqrt"
        assert busca.melhor_class_weight == "balanced"
        assert 0.5 < busca.f1_cv <= 1.0
        assert busca.desvio_f1_cv >= 0
        assert set(busca.parametros) == {
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "class_weight",
        }
        assert {"profundidade", "folhas_minimas", "max_features", "peso_classes", "f1_cv"} <= set(
            busca.tabela.columns
        )

    def test_busca_reprodutivel(self, base_pequena):
        a = buscar_hiperparametros(
            base_pequena, grade=GRADE_MINIMA, folds=2, n_estimators=8, n_jobs=1
        )
        b = buscar_hiperparametros(
            base_pequena, grade=GRADE_MINIMA, folds=2, n_estimators=8, n_jobs=1
        )
        assert a.f1_cv == pytest.approx(b.f1_cv)
        assert a.parametros == b.parametros

    def test_folds_invalidos(self, base_pequena):
        with pytest.raises(ValueError, match="pelo menos 2"):
            buscar_hiperparametros(base_pequena, grade=GRADE_MINIMA, folds=1)

    def test_treino_final(self, base_pequena):
        modelo, resultado = treinar_final(
            base_pequena,
            max_depth=8,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            fracao_teste=0.25,
            n_estimators=10,
        )
        assert isinstance(resultado, Resultado)
        assert resultado.tp + resultado.fp + resultado.tn + resultado.fn == 600
        assert 0.5 < resultado.roc_auc <= 1.0
        assert 0.0 <= resultado.f1 <= 1.0
        assert 0.0 <= resultado.precisao <= 1.0
        assert 0.0 <= resultado.revocacao <= 1.0
        assert 0.0 <= resultado.especificidade <= 1.0
        assert resultado.limiar == 0.5
        assert resultado.n_estimators == 10
        X, _ = matriz(base_pequena.head(5))
        prob = modelo.predict_proba(X)[:, 1]
        assert len(prob) == 5
        assert ((prob >= 0) & (prob <= 1)).all()

    def test_importancia_impureza_soma_um(self, base_pequena):
        modelo, _ = treinar_final(
            base_pequena,
            max_depth=8,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            fracao_teste=0.25,
            n_estimators=10,
        )
        importancias = importancia_impureza(modelo)
        assert importancias.sum() == pytest.approx(1.0)
        assert importancias.is_monotonic_decreasing
        assert len(importancias) == 22

    def test_importancia_permutacao(self, base_pequena):
        modelo, _ = treinar_final(
            base_pequena,
            max_depth=8,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            fracao_teste=0.25,
            n_estimators=10,
        )
        _, teste = dividir(base_pequena, fracao_teste=0.25)
        X_teste = teste[PREDITORAS].head(250)
        y_teste = teste["loan_status"].head(250)
        tabela = importancia_permutacao(
            modelo,
            X_teste,
            y_teste,
            scoring="f1",
            n_repeats=1,
            n_jobs=1,
        )
        assert list(tabela.columns) == ["importancia", "desvio"]
        assert set(tabela.index) == set(PREDITORAS)
        assert tabela["desvio"].ge(0).all()
        assert tabela["importancia"].is_monotonic_decreasing

    def test_importancia_permutacao_repeats_invalido(self, base_pequena):
        modelo, _ = treinar_final(
            base_pequena,
            max_depth=8,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            fracao_teste=0.25,
            n_estimators=5,
        )
        _, teste = dividir(base_pequena, fracao_teste=0.25)
        with pytest.raises(ValueError, match="n_repeats"):
            importancia_permutacao(
                modelo,
                teste[PREDITORAS].head(20),
                teste["loan_status"].head(20),
                n_repeats=0,
            )
