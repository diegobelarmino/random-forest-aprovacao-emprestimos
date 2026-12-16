import json

import pytest

from emprestimo.features import matriz
from emprestimo.modelo import treinar_final
from emprestimo.persistencia import carregar_modelo, salvar_modelo


@pytest.fixture
def modelo_treinado(base_pequena):
    return treinar_final(
        base_pequena,
        max_depth=8,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        fracao_teste=0.25,
        n_estimators=10,
    )


def test_salvar_e_carregar(tmp_path, modelo_treinado, base_pequena):
    modelo, resultado = modelo_treinado
    caminho_modelo, caminho_card = salvar_modelo(modelo, resultado, tmp_path)

    assert caminho_modelo.exists()
    assert caminho_card.exists()
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    assert card["algoritmo"] == "RandomForestClassifier"
    assert card["parametros"]["n_estimators"] == 10
    assert card["limiar"] == 0.5
    assert card["metricas_teste"]["f1"] == pytest.approx(resultado.f1)
    assert len(card["preditores"]) == 13

    carregado, card_carregado = carregar_modelo(tmp_path)
    assert card_carregado == card
    X, _ = matriz(base_pequena.head(8))
    assert (carregado.predict_proba(X)[:, 1] == modelo.predict_proba(X)[:, 1]).all()


def test_carregar_ausente(tmp_path):
    with pytest.raises(FileNotFoundError, match="ausente"):
        carregar_modelo(tmp_path / "nao_existe")


def test_joblib_invalido(tmp_path):
    (tmp_path / "modelo.joblib").write_text("não é um joblib", encoding="utf-8")
    (tmp_path / "model_card.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError):
        carregar_modelo(tmp_path)
