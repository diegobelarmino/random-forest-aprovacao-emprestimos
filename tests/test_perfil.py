import pandas as pd
import pytest

from emprestimo.dados import NUMERICAS
from emprestimo.perfil import (
    balanceamento,
    correlacoes,
    descritivas_por_classe,
    faixas_percentual_renda,
    taxa_por,
    taxas_categoricas,
)


class TestPerfil:
    def test_balanceamento(self, base):
        tabela = balanceamento(base)
        assert tabela["classe"].tolist() == [0, 1]
        assert tabela["registros"].tolist() == [35_000, 10_000]
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert tabela.loc[1, "proporcao"] == pytest.approx(10_000 / 45_000)

    def test_descritivas_por_classe(self, base):
        tabela = descritivas_por_classe(base)
        assert list(tabela.index) == NUMERICAS
        assert {"media_rejeitado", "media_aprovado", "diferenca_relativa"} <= set(tabela.columns)
        assert (
            tabela.loc["loan_percent_income", "media_aprovado"]
            > tabela.loc["loan_percent_income", "media_rejeitado"]
        )
        assert (
            tabela.loc["person_income", "media_aprovado"]
            < tabela.loc["person_income", "media_rejeitado"]
        )

    def test_correlacoes_ordenadas_por_absoluto(self, base):
        correlacoes_alvo = correlacoes(base)
        assert len(correlacoes_alvo) == len(NUMERICAS)
        assert correlacoes_alvo.index[0] == "loan_percent_income"
        absolutos = correlacoes_alvo.abs().tolist()
        assert absolutos == sorted(absolutos, reverse=True)
        assert correlacoes_alvo["loan_int_rate"] == pytest.approx(0.332, abs=0.01)

    def test_taxa_por_categoria(self, base):
        tabela = taxa_por(base, "previous_loan_defaults_on_file")
        assert tabela.loc["Yes", "taxa"] == 0.0
        assert tabela.loc["No", "taxa"] == pytest.approx(10_000 / 22_142)
        assert tabela["registros"].sum() == len(base)
        assert tabela["taxa"].is_monotonic_decreasing

    def test_taxa_por_coluna_invalida(self, base):
        with pytest.raises(ValueError, match="desconhecida"):
            taxa_por(base, "person_age")

    def test_taxas_categoricas_completas(self, base):
        taxas = taxas_categoricas(base)
        assert set(taxas) == {
            "person_gender",
            "person_education",
            "person_home_ownership",
            "loan_intent",
            "previous_loan_defaults_on_file",
        }
        for tabela in taxas.values():
            assert tabela["registros"].sum() == len(base)
            assert tabela["taxa"].between(0, 1).all()

    def test_faixas_percentual_renda(self, base):
        faixas = faixas_percentual_renda(base)
        assert faixas["registros"].sum() == len(base)
        assert list(faixas.index) == [
            "até 5%",
            "5–10%",
            "10–15%",
            "15–20%",
            "20–30%",
            "acima de 30%",
        ]
        assert isinstance(faixas, pd.DataFrame)
        assert faixas["taxa"].between(0, 1).all()
