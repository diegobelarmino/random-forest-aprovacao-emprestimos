"""Figuras do relatório (backend Agg, sem depender de display)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .avaliacao import matriz, metricas
from .dados import ALVO, CATEGORICAS
from .perfil import (
    balanceamento as tabela_balanceamento,
)
from .perfil import (
    correlacoes,
    faixas_percentual_renda,
    taxa_por,
)

AZUL = "#1f4e79"
VERMELHO = "#b3392e"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"

NOMES_AMIGAVEIS = {
    "person_age": "Idade",
    "person_gender": "Gênero",
    "person_education": "Escolaridade",
    "person_income": "Renda anual",
    "person_emp_exp": "Experiência profissional",
    "person_home_ownership": "Moradia",
    "loan_amnt": "Valor do empréstimo",
    "loan_intent": "Finalidade",
    "loan_int_rate": "Taxa de juros",
    "loan_percent_income": "Comprometimento da renda",
    "cb_person_cred_hist_length": "Histórico de crédito (anos)",
    "credit_score": "Pontuação de crédito",
    "previous_loan_defaults_on_file": "Inadimplência anterior",
}

TITULOS_CATEGORIAS = {
    "previous_loan_defaults_on_file": "Inadimplência anterior",
    "person_home_ownership": "Moradia",
    "loan_intent": "Finalidade",
    "person_education": "Escolaridade",
    "person_gender": "Gênero",
}


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.1f}%".replace(".", ",")


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destino


def _rotulo_impureza(nome: str) -> str:
    base = nome.split("__", 1)[-1]
    if base in NOMES_AMIGAVEIS:
        return NOMES_AMIGAVEIS[base]
    for chave, rotulo in NOMES_AMIGAVEIS.items():
        prefixo = f"{chave}_"
        if base.startswith(prefixo):
            return f"{rotulo}: {base[len(prefixo) :]}"
    return base


def balanceamento(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = tabela_balanceamento(base).set_index("classe")
    fig, eixo = plt.subplots(figsize=(7, 4.2))
    rotulos = ["Rejeitado (0)", "Aprovado (1)"]
    valores = [int(tabela.loc[0, "registros"]), int(tabela.loc[1, "registros"])]
    proporcoes = [float(tabela.loc[0, "proporcao"]), float(tabela.loc[1, "proporcao"])]
    barras = eixo.bar(rotulos, valores, color=[VERMELHO, AZUL], width=0.5)
    eixo.bar_label(
        barras,
        labels=[f"{_milhar(v)}\n({_pct(p)})" for v, p in zip(valores, proporcoes, strict=True)],
        padding=4,
        fontsize=10,
    )
    eixo.set_title(f"Distribuição da variável-alvo ({_pct(proporcoes[1])} aprovados)")
    eixo.set_ylabel("Registros")
    eixo.set_ylim(0, max(valores) * 1.22)
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def distribuicoes_por_classe(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    especificacoes = [
        ("loan_int_rate", "Taxa de juros (%)", False),
        ("loan_percent_income", "Parcela da renda comprometida", False),
        ("person_income", "Renda anual (escala log)", True),
        ("credit_score", "Pontuação de crédito", False),
    ]
    fig, eixos = plt.subplots(2, 2, figsize=(12, 7))
    for eixo, (coluna, titulo, log) in zip(eixos.ravel(), especificacoes, strict=True):
        for classe, cor, rotulo in ((0, VERMELHO, "Rejeitado"), (1, AZUL, "Aprovado")):
            valores = base.loc[base[ALVO] == classe, coluna]
            eixo.hist(valores, bins=40, alpha=0.55, color=cor, density=True, label=rotulo)
        if log:
            eixo.set_xscale("log")
        eixo.set_title(titulo)
        eixo.set_ylabel("Densidade")
        eixo.legend(frameon=False, fontsize=8)
        eixo.grid(axis="y", linestyle=":", alpha=0.5)
    fig.suptitle("Distribuições das principais numéricas por classe", fontweight="bold")
    return _salvar(fig, destino)


def taxas_por_categoria(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(2, 3, figsize=(14, 8))
    for eixo, coluna in zip(eixos.ravel()[:5], CATEGORICAS, strict=True):
        tabela = taxa_por(base, coluna).sort_values("taxa")
        barras = eixo.bar(tabela.index.astype(str), tabela["taxa"] * 100, color=AZUL, width=0.65)
        eixo.bar_label(barras, fmt="%.1f%%", padding=2, fontsize=8)
        eixo.set_title(TITULOS_CATEGORIAS[coluna])
        eixo.set_ylabel("Taxa de aprovação (%)")
        eixo.set_ylim(0, 100)
        eixo.tick_params(axis="x", rotation=20, labelsize=8)
        eixo.grid(axis="y", linestyle=":", alpha=0.6)

    eixo_faixas = eixos.ravel()[-1]
    faixas = faixas_percentual_renda(base)
    barras = eixo_faixas.bar(
        faixas.index.astype(str), faixas["taxa"] * 100, color=VERMELHO, width=0.65
    )
    eixo_faixas.bar_label(barras, fmt="%.1f%%", padding=2, fontsize=8)
    eixo_faixas.set_title("Comprometimento da renda")
    eixo_faixas.set_ylabel("Taxa de aprovação (%)")
    eixo_faixas.set_ylim(0, 100)
    eixo_faixas.tick_params(axis="x", rotation=20, labelsize=8)
    eixo_faixas.grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Taxa de aprovação por categoria e comprometimento da renda", fontweight="bold")
    return _salvar(fig, destino)


def correlacao_alvo(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    correlacoes_alvo = correlacoes(base).sort_values()
    cores = [AZUL if valor >= 0 else VERMELHO for valor in correlacoes_alvo]
    fig, eixo = plt.subplots(figsize=(8.5, 4.8))
    barras = eixo.barh(
        [NOMES_AMIGAVEIS.get(nome, nome) for nome in correlacoes_alvo.index],
        correlacoes_alvo.to_numpy(),
        color=cores,
    )
    eixo.bar_label(barras, fmt="%.3f", padding=3, fontsize=8)
    eixo.axvline(0, color=CINZA, linewidth=0.8)
    eixo.set_title("Correlação de Pearson com aprovação (loan_status)")
    eixo.set_xlabel("Correlação")
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def curvas(y_real: np.ndarray, probabilidade: np.ndarray, destino: Path) -> Path:
    _estilo()
    metricas_teste = metricas(y_real, probabilidade, 0.5)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    fpr, tpr, _ = roc_curve(y_real, probabilidade)
    eixos[0].plot(fpr, tpr, color=AZUL, linewidth=2)
    eixos[0].plot([0, 1], [0, 1], ":", color=CINZA)
    eixos[0].set_title(f"Curva ROC (AUC = {metricas_teste['roc_auc']:.3f})")
    eixos[0].set_xlabel("Falsos positivos (1 - especificidade)")
    eixos[0].set_ylabel("Verdadeiros positivos (revocação)")

    precisao, revocacao, _ = precision_recall_curve(y_real, probabilidade)
    prevalencia = float(np.mean(y_real))
    eixos[1].plot(revocacao, precisao, color=VERMELHO, linewidth=2)
    eixos[1].axhline(prevalencia, linestyle=":", color=CINZA)
    eixos[1].set_title(f"Curva precisão-revocação (PR-AUC = {metricas_teste['pr_auc']:.3f})")
    eixos[1].set_xlabel("Revocação (aprovados encontrados)")
    eixos[1].set_ylabel("Precisão")

    for eixo in eixos:
        eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def matriz_confusao(
    y_real: np.ndarray, probabilidade: np.ndarray, limiar: float, destino: Path
) -> Path:
    _estilo()
    valores = matriz(y_real, probabilidade, limiar)
    fig, eixo = plt.subplots(figsize=(6.2, 5.2))
    eixo.imshow(valores, cmap="Blues")
    nomes = ["Rejeitado", "Aprovado"]
    eixo.set_xticks([0, 1])
    eixo.set_yticks([0, 1])
    eixo.set_xticklabels(nomes)
    eixo.set_yticklabels(nomes)
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Real")
    for i in range(2):
        total_linha = int(valores[i].sum())
        for j in range(2):
            valor = int(valores[i, j])
            percentual = valor / total_linha if total_linha else 0.0
            eixo.text(
                j,
                i,
                f"{_milhar(valor)}\n({_pct(percentual)})",
                ha="center",
                va="center",
                fontsize=11,
                color="#1b1b1b" if valores[i, j] < valores.max() * 0.6 else "white",
            )
    eixo.set_title(f"Matriz de confusão (limiar {limiar:.2f})")
    return _salvar(fig, destino)


def metricas_por_limiar(tabela: pd.DataFrame, y_real: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    for coluna, cor, rotulo in (
        ("revocacao", AZUL, "Revocação (aprovados)"),
        ("especificidade", VERMELHO, "Especificidade (rejeitados)"),
        ("precisao", CINZA, "Precisão"),
        ("f1", "#2e7d4f", "F1"),
    ):
        eixos[0].plot(tabela["limiar"], tabela[coluna], "o-", markersize=3, color=cor, label=rotulo)
    melhor = tabela.loc[tabela["f1"].idxmax()]
    eixos[0].axvline(melhor["limiar"], linestyle="--", color="#2e7d4f", alpha=0.6)
    eixos[0].annotate(
        f"máx. F1: {melhor['f1']:.3f}\nlimiar {melhor['limiar']:.2f}",
        (melhor["limiar"], melhor["f1"]),
        textcoords="offset points",
        xytext=(8, -28),
        fontsize=8,
    )
    eixos[0].set_title("Métricas por limiar de decisão")
    eixos[0].set_xlabel("Limiar")
    eixos[0].set_ylabel("Proporção")
    eixos[0].set_ylim(-0.02, 1.02)
    eixos[0].legend(frameon=False, fontsize=8, loc="lower left")
    eixos[0].grid(linestyle=":", alpha=0.6)

    eixos[1].plot(
        tabela["limiar"], tabela["taxa_aprovados_prevista"] * 100, "o-", color=AZUL, markersize=3
    )
    eixos[1].axhline(float(np.mean(y_real)) * 100, linestyle="--", color=CINZA)
    eixos[1].annotate(
        f"taxa real: {float(np.mean(y_real)) * 100:.1f}%",
        (tabela["limiar"].iloc[-1], float(np.mean(y_real)) * 100),
        textcoords="offset points",
        xytext=(-85, 8),
        fontsize=8,
    )
    eixos[1].set_title("Taxa de aprovados prevista pelo limiar")
    eixos[1].set_xlabel("Limiar")
    eixos[1].set_ylabel("Aprovações previstas (%)")
    eixos[1].grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def importancias(impureza: pd.Series, permutacao: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.2))

    topo = impureza.head(12).sort_values()
    eixos[0].barh(
        [_rotulo_impureza(nome) for nome in topo.index],
        topo.to_numpy(),
        color=AZUL,
    )
    eixos[0].set_title("Importância por impureza (top 12, treino)")
    eixos[0].set_xlabel("Importância")
    eixos[0].tick_params(axis="y", labelsize=8)
    eixos[0].grid(axis="x", linestyle=":", alpha=0.6)

    ordenada = permutacao.sort_values("importancia")
    cores = [AZUL if valor >= 0 else VERMELHO for valor in ordenada["importancia"]]
    eixos[1].barh(
        [NOMES_AMIGAVEIS.get(nome, nome) for nome in ordenada.index],
        ordenada["importancia"],
        xerr=ordenada["desvio"],
        color=cores,
        error_kw={"ecolor": CINZA, "capsize": 2, "lw": 0.8},
    )
    eixos[1].axvline(0, color=CINZA, linewidth=0.8)
    eixos[1].set_title("Importância por permutação (ROC-AUC, teste)")
    eixos[1].set_xlabel("Queda média no ROC-AUC ao permutar")
    eixos[1].tick_params(axis="y", labelsize=8)
    eixos[1].grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    y_teste: np.ndarray,
    probabilidade: np.ndarray,
    tabela_limiares: pd.DataFrame,
    impureza: pd.Series,
    permutacao: pd.DataFrame,
    pasta: Path,
    limiar: float = 0.5,
) -> dict[str, Path]:
    """Gera as oito figuras do relatório."""
    pasta = Path(pasta)
    return {
        "balanceamento": balanceamento(base, pasta / "01_balanceamento.png"),
        "distribuicoes": distribuicoes_por_classe(base, pasta / "02_distribuicoes_por_classe.png"),
        "categorias": taxas_por_categoria(base, pasta / "03_taxas_por_categoria.png"),
        "correlacoes": correlacao_alvo(base, pasta / "04_correlacao_alvo.png"),
        "curvas": curvas(y_teste, probabilidade, pasta / "05_curvas_roc_pr.png"),
        "matriz": matriz_confusao(y_teste, probabilidade, limiar, pasta / "06_matriz_confusao.png"),
        "limiares": metricas_por_limiar(
            tabela_limiares, y_teste, pasta / "07_metricas_por_limiar.png"
        ),
        "importancias": importancias(impureza, permutacao, pasta / "08_importancias.png"),
    }
