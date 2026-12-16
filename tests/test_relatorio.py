import json

import pytest
from conftest import CSV

from emprestimo.relatorio import gerar_relatorio

GRADE_MINIMA = {
    "modelo__max_depth": [None],
    "modelo__min_samples_leaf": [5],
    "modelo__max_features": ["sqrt"],
    "modelo__class_weight": ["balanced"],
}


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(
        pasta / "relatorio.md",
        pasta / "figuras",
        dados=CSV,
        grade=GRADE_MINIMA,
        n_jobs=1,
        repeticoes_permutacao=1,
        n_estimators=8,
    )
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo executivo",
        "1. Dados e qualidade",
        "2. Análise exploratória",
        "3. Preparação e metodologia",
        "4. Seleção do modelo",
        "5. Avaliação final no conjunto de teste",
        "6. Interpretação do modelo",
        "7. Limitações e recomendações",
        "8. Reprodutibilidade",
        "9. Conclusão",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_a_base_e_as_13_preditores(relatorio):
    _, texto = relatorio
    assert "45.000" in texto
    assert "13 preditoras" in texto
    assert "SMOTENC" in texto
    assert "loan_status" in texto


def test_relatorio_destaca_regra_e_metricas(relatorio):
    _, texto = relatorio
    assert "previous_loan_defaults_on_file" in texto
    assert "22.858" in texto
    assert "F1" in texto
    assert "ROC-AUC" in texto
    assert "Baseline" in texto


def test_relatorio_gera_oito_figuras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent / "figuras"
    pngs = {p.name for p in pasta.glob("*.png")}
    assert pngs == {
        "01_balanceamento.png",
        "02_distribuicoes_por_classe.png",
        "03_taxas_por_categoria.png",
        "04_correlacao_alvo.png",
        "05_curvas_roc_pr.png",
        "06_matriz_confusao.png",
        "07_metricas_por_limiar.png",
        "08_importancias.png",
    }
    for nome in pngs:
        assert (pasta / nome).stat().st_size > 0


def test_relatorio_gera_extras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent
    for nome in (
        "busca_hiperparametros.csv",
        "importancias.csv",
        "importancias_impureza.csv",
        "limiares.csv",
        "metricas_por_grupo.csv",
        "metricas.json",
    ):
        assert (pasta / nome).exists(), nome

    dados = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
    assert dados["dados"]["resumo"]["registros"] == 45_000
    assert dados["modelo"]["busca_cv"]["candidatos_avaliados"] == 1
    assert 0 < dados["modelo"]["resultado"]["f1"] <= 1
    assert len(dados["dados"]["preditores"]) == 13


def test_relatorio_sem_figuras(tmp_path, base_pequena):
    dados = tmp_path / "dados.csv"
    base_pequena.to_csv(dados, index=False)
    destino = gerar_relatorio(
        tmp_path / "relatorio.md",
        None,
        dados=dados,
        grade=GRADE_MINIMA,
        n_jobs=1,
        figuras=False,
        salvar_extras=False,
        repeticoes_permutacao=1,
        n_estimators=5,
    )
    assert destino.exists()
    assert "Figuras não geradas" in destino.read_text(encoding="utf-8")
    assert not (tmp_path / "figuras").exists()
