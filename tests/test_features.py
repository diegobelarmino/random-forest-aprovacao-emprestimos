import numpy as np
import pytest

from emprestimo.dados import ALVO, CATEGORICAS, PREDITORAS, ErroDeDados
from emprestimo.features import (
    construir_pipeline,
    construir_preprocessador,
    matriz,
    montar_linha,
    nomes_das_features,
)


@pytest.fixture
def linha_valida() -> dict[str, object]:
    return {
        "person_age": 28,
        "person_gender": "female",
        "person_education": "Bachelor",
        "person_income": 65000.0,
        "person_emp_exp": 4,
        "person_home_ownership": "RENT",
        "loan_amnt": 12000.0,
        "loan_intent": "EDUCATION",
        "loan_int_rate": 11.5,
        "loan_percent_income": 0.18,
        "cb_person_cred_hist_length": 4,
        "credit_score": 680,
        "previous_loan_defaults_on_file": "No",
    }


class TestMatriz:
    def test_x_e_y(self, base):
        X, y = matriz(base)
        assert list(X.columns) == PREDITORAS
        assert y.name == ALVO
        assert len(X) == len(y) == len(base)
        assert ALVO not in X.columns

    def test_copia_sem_mutar_original(self, base):
        X, _ = matriz(base)
        X.iloc[0, 0] = -999
        assert base.iloc[0]["person_age"] > 0


class TestPreprocessador:
    def test_dimensoes_e_nomes(self, base):
        pre = construir_preprocessador()
        X, _ = matriz(base)
        transformado = pre.fit_transform(X)
        nomes = nomes_das_features(pre)
        assert transformado.shape == (len(base), 22)
        assert len(nomes) == 22
        assert sum(nome.startswith("num__") for nome in nomes) == 8
        assert sum(nome.startswith("cat__") for nome in nomes) == 14
        assert "num__person_age" in nomes
        assert "cat__person_gender_male" in nomes
        assert not np.isnan(transformado).any()

    def test_categorias_desconhecidas_ignoradas(self, base):
        pre = construir_preprocessador()
        X, _ = matriz(base)
        pre.fit(X)
        amostra = X.head(1).copy()
        amostra.iloc[0, amostra.columns.get_loc("person_gender")] = "outro"
        with pytest.warns(UserWarning):
            resultado = pre.transform(amostra)
        assert resultado.shape == (1, 22)
        assert not np.isnan(resultado).any()

    def test_categorias_sao_as_cinco_colunas(self):
        assert len(CATEGORICAS) == 5

    def test_construir_pipeline(self):
        from sklearn.ensemble import RandomForestClassifier

        pipeline = construir_pipeline(RandomForestClassifier(n_estimators=5))
        assert set(pipeline.named_steps) == {"preprocessamento", "modelo"}


class TestMontarLinha:
    def test_linha_valida(self, linha_valida):
        linha = montar_linha(linha_valida)
        assert linha.shape == (1, 13)
        assert list(linha.columns) == PREDITORAS
        assert linha.loc[0, "person_age"] == 28
        assert linha.loc[0, "previous_loan_defaults_on_file"] == "No"

    def test_variavel_ausente(self, linha_valida):
        del linha_valida["credit_score"]
        with pytest.raises(ValueError, match="Variáveis ausentes"):
            montar_linha(linha_valida)

    def test_categoria_invalida(self, linha_valida):
        linha_valida["person_home_ownership"] = "CASTELO"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            montar_linha(linha_valida)

    def test_valor_fora_da_faixa(self, linha_valida):
        linha_valida["loan_percent_income"] = 1.2
        with pytest.raises(ErroDeDados, match="0 e 1"):
            montar_linha(linha_valida)

    def test_valor_nao_numerico(self, linha_valida):
        linha_valida["person_income"] = "muito"
        with pytest.raises(ErroDeDados, match="nulos"):
            montar_linha(linha_valida)
