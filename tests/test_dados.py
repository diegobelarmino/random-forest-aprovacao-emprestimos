import pandas as pd
import pytest

from emprestimo.dados import (
    ALVO,
    COLUNAS,
    PREDITORAS,
    ErroDeDados,
    anomalias,
    carregar,
    resumo,
    resumo_inadimplencia,
    taxa_aprovacao,
    validar,
)


class TestCarregar:
    def test_formato_oficial(self, base):
        assert list(base.columns) == COLUNAS
        assert len(PREDITORAS) == 13
        assert len(base) == 45_000

    def test_sem_nulos_nem_duplicatas(self, base):
        assert not base.isna().any().any()
        assert not base.duplicated().any()

    def test_tipos(self, base):
        assert base["person_age"].dtype.kind == "i"
        assert base["cb_person_cred_hist_length"].dtype.kind == "i"
        assert base["loan_status"].dtype.kind == "i"

    def test_taxa_de_aprovacao(self, base):
        assert taxa_aprovacao(base) == pytest.approx(0.2222, abs=1e-3)

    def test_resumo(self, base):
        info = resumo(base)
        assert info["registros"] == 45_000
        assert info["colunas"] == 14
        assert info["preditores"] == 13
        assert info["aprovados"] == 10_000
        assert info["rejeitados"] == 35_000
        assert info["nulos"] == 0
        assert info["duplicados"] == 0

    def test_regra_de_inadimplencia(self, base):
        regra = resumo_inadimplencia(base)
        assert regra["yes_total"] == 22_858
        assert regra["yes_aprovados"] == 0
        assert regra["no_total"] == 22_142
        assert regra["no_aprovados"] == 10_000
        assert regra["no_taxa"] == pytest.approx(10_000 / 22_142)
        assert regra["yes_total"] + regra["no_total"] == len(base)

    def test_anomalias(self, base):
        anom = anomalias(base)
        assert anom["idade_acima_de_100"] == 7
        assert anom["idade_maxima"] == 144
        assert anom["renda_acima_de_1_milhao"] == 24
        assert anom["experiencia_incompativel"] == 0
        assert anom["historico_incompativel"] == 873
        assert anom["percentual_renda_divergente"] == 0
        assert anom["maior_diferenca_percentual_renda"] == pytest.approx(0.01, abs=1e-9)

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"person_age": [25.0], "loan_status": [1]}).to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_csv_com_nulo(self, tmp_path, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "person_income"] = None
        caminho = tmp_path / "nulo.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)

    def test_idade_fracionaria(self, tmp_path, base):
        copia = base.head(120).copy()
        copia["person_age"] = copia["person_age"].astype(float)
        copia.loc[copia.index[0], "person_age"] = 25.5
        caminho = tmp_path / "fracionaria.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="inteiros"):
            carregar(caminho)


class TestValidar:
    def test_base_valida(self, base_pequena):
        validar(base_pequena)

    def test_alvo_invalido(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], ALVO] = 2
        with pytest.raises(ErroDeDados, match="0 ou 1"):
            validar(copia)

    def test_renda_nao_positiva(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "person_income"] = 0
        with pytest.raises(ErroDeDados, match="positiva"):
            validar(copia)

    def test_emprestimo_nao_positivo(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "loan_amnt"] = -1
        with pytest.raises(ErroDeDados, match="positivo"):
            validar(copia)

    @pytest.mark.parametrize(
        ("coluna", "valor", "mensagem"),
        [
            ("loan_int_rate", 150.0, "0 e 100"),
            ("loan_percent_income", 1.5, "0 e 1"),
            ("credit_score", 200, "300 e 850"),
            ("person_emp_exp", -1, "negativa"),
            ("cb_person_cred_hist_length", -2, "negativo"),
            ("person_age", 0, "positiva"),
        ],
    )
    def test_faixas_invalidas(self, base, coluna, valor, mensagem):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], coluna] = valor
        with pytest.raises(ErroDeDados, match=mensagem):
            validar(copia)

    def test_categoria_desconhecida(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "loan_intent"] = "OUTRO"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))

    def test_sem_alvo_para_predicao(self, base):
        linha = base[PREDITORAS].head(1).copy()
        validar(linha, exigir_alvo=False)

    def test_sem_alvo_ainda_valida_categoria(self, base):
        linha = base[PREDITORAS].head(1).copy()
        linha.loc[linha.index[0], "person_gender"] = "outro"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            validar(linha, exigir_alvo=False)
