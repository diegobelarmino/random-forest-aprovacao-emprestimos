import numpy as np
import pytest

from emprestimo.avaliacao import (
    baseline_maioria,
    matriz,
    melhor_limiar_por_f1,
    metricas,
    metricas_por_grupo,
    tabela_limiares,
)
from emprestimo.dados import ALVO


class TestMetricas:
    def test_classificacao_perfeita(self):
        y = np.array([0, 0, 1, 1])
        prob = np.array([0.05, 0.1, 0.9, 0.95])
        resultado = metricas(y, prob)
        assert resultado["tp"] == 2
        assert resultado["tn"] == 2
        assert resultado["fp"] == 0
        assert resultado["fn"] == 0
        assert resultado["revocacao"] == 1.0
        assert resultado["especificidade"] == 1.0
        assert resultado["precisao"] == 1.0
        assert resultado["f1"] == 1.0
        assert resultado["acuracia"] == 1.0
        assert resultado["acuracia_balanceada"] == 1.0
        assert resultado["roc_auc"] == 1.0
        assert resultado["pr_auc"] == 1.0

    def test_rejeitar_todos(self):
        y = np.array([0, 1, 0, 1, 1])
        resultado = metricas(y, np.zeros(5))
        assert resultado["tp"] == 0
        assert resultado["revocacao"] == 0.0
        assert resultado["precisao"] == 0.0
        assert resultado["f1"] == 0.0
        assert resultado["especificidade"] == 1.0
        assert resultado["acuracia"] == pytest.approx(0.4)
        assert resultado["roc_auc"] == 0.5

    def test_limiar_controla_decisao(self):
        y = np.array([0, 1])
        prob = np.array([0.2, 0.8])
        assert metricas(y, prob, 0.5)["f1"] == 1.0
        assert metricas(y, prob, 0.9)["revocacao"] == 0.0
        assert metricas(y, prob, 0.1)["precisao"] == 0.5

    def test_matriz_de_confusao(self):
        y = np.array([0, 0, 1, 1, 1])
        prob = np.array([0.1, 0.7, 0.4, 0.8, 0.9])
        valores = matriz(y, prob, 0.5)
        assert valores.shape == (2, 2)
        assert valores.sum() == len(y)
        assert valores.tolist() == [[1, 1], [1, 2]]

    def test_dados_invalidos(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            metricas([0, 1], [0.5])
        with pytest.raises(ValueError, match="0 e 1"):
            metricas([0, 2], [0.2, 0.8])
        with pytest.raises(ValueError, match="entre 0 e 1"):
            metricas([0, 1], [0.2, 1.2])
        with pytest.raises(ValueError, match="limiar"):
            metricas([0, 1], [0.2, 0.8], 1.2)
        with pytest.raises(ValueError, match="pelo menos"):
            metricas([], [])

    def test_classe_unica_retorna_nan_para_auc(self):
        resultado = metricas([0, 0, 0], [0.1, 0.2, 0.3])
        assert np.isnan(resultado["roc_auc"])
        assert np.isnan(resultado["pr_auc"])
        assert resultado["especificidade"] == 1.0

    def test_avaliacao_na_base(self, base):
        y = base[ALVO]
        resultado = metricas(y, np.full(len(y), 0.5))
        assert 0 <= resultado["f1"] <= 1
        assert 0 <= resultado["acuracia"] <= 1
        assert resultado["roc_auc"] == 0.5


class TestLimiares:
    def test_tabela_padrao(self):
        y = np.array([0, 0, 1, 1])
        prob = np.array([0.1, 0.4, 0.6, 0.9])
        tabela = tabela_limiares(y, prob)
        assert len(tabela) == 19
        assert list(tabela.columns) == [
            "limiar",
            "revocacao",
            "especificidade",
            "precisao",
            "f1",
            "acuracia",
            "taxa_aprovados_prevista",
        ]
        assert tabela["f1"].between(0, 1).all()
        assert tabela["taxa_aprovados_prevista"].between(0, 1).all()

    def test_limiares_customizados(self):
        tabela = tabela_limiares([0, 1], [0.2, 0.8], limiares=[0.1, 0.5, 0.9])
        assert tabela["limiar"].tolist() == [0.1, 0.5, 0.9]

    def test_melhor_limiar_por_f1(self):
        y = np.array([0, 0, 1, 1])
        prob = np.array([0.05, 0.2, 0.7, 0.95])
        melhor = melhor_limiar_por_f1(y, prob)
        assert melhor["f1"] == pytest.approx(1.0)
        assert 0.05 <= melhor["limiar"] <= 0.95
        assert melhor["revocacao"] == 1.0
        assert melhor["especificidade"] == 1.0


class TestBaseline:
    def test_baseline_rejeitar_todos(self, base):
        piso = baseline_maioria(base[ALVO])
        assert piso["acuracia"] == pytest.approx(1 - base[ALVO].mean())
        assert piso["f1"] == 0.0
        assert piso["revocacao"] == 0.0
        assert piso["especificidade"] == 1.0


class TestMetricasPorGrupo:
    def test_grupos_com_classe_unica(self):
        y = np.array([0, 1, 0, 0, 0, 0])
        prob = np.array([0.2, 0.8, 0.1, 0.3, 0.7, 0.4])
        grupos = np.array(["A", "A", "A", "B", "B", "B"])
        tabela = metricas_por_grupo(y, prob, grupos)
        assert tabela["grupo"].tolist() == ["A", "B"]
        assert tabela.loc[0, "registros"] == 3
        assert tabela.loc[0, "f1"] == pytest.approx(1.0)
        assert tabela.loc[0, "roc_auc"] == pytest.approx(1.0)
        assert np.isnan(tabela.loc[1, "roc_auc"])
        assert tabela.loc[1, "taxa_real_aprovacao"] == pytest.approx(0.0)

    def test_tamanho_incompativel(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            metricas_por_grupo([0, 1], [0.2, 0.8], ["A"])
