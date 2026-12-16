from conftest import CSV

from emprestimo.cli import main
from emprestimo.modelo import treinar_final
from emprestimo.persistencia import salvar_modelo


def _argumentos_prever(pasta_modelo: str) -> list[str]:
    return [
        "prever",
        "--idade",
        "28",
        "--genero",
        "female",
        "--escolaridade",
        "Bachelor",
        "--renda",
        "65000",
        "--experiencia",
        "4",
        "--moradia",
        "RENT",
        "--valor-emprestimo",
        "12000",
        "--finalidade",
        "EDUCATION",
        "--taxa-juros",
        "11.5",
        "--percentual-renda",
        "0.18",
        "--historico-credito",
        "4",
        "--pontuacao-credito",
        "680",
        "--inadimplencia",
        "No",
        "--modelo",
        pasta_modelo,
    ]


def test_resumo(capsys):
    codigo = main(["resumo", "--dados", str(CSV)])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "45.000" in saida
    assert "22,22%" in saida
    assert "inadimplencia Yes" in saida
    assert "inadimplencia No" in saida


def test_resumo_arquivo_inexistente(tmp_path, capsys):
    codigo = main(["resumo", "--dados", str(tmp_path / "nada.csv")])
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "erro:" in erro


def test_comando_invalido(capsys):
    codigo = main(["voar"])
    assert codigo == 2


def test_help(capsys):
    codigo = main(["--help"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "aprovação de empréstimos" in saida


def test_prever_sem_modelo(tmp_path, capsys):
    codigo = main(_argumentos_prever(str(tmp_path / "modelo_ausente")))
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "ausente" in erro


def test_prever_com_modelo_salvo(tmp_path, base_pequena, capsys):
    modelo, resultado = treinar_final(
        base_pequena,
        max_depth=8,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        fracao_teste=0.25,
        n_estimators=8,
    )
    salvar_modelo(modelo, resultado, tmp_path)
    codigo = main(_argumentos_prever(str(tmp_path)))
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "probabilidade de aprovacao" in saida
    assert "limiar:" in saida
    assert "decisao:" in saida
    assert "APROVADO" in saida or "REJEITADO" in saida
