"""Relatório completo do desafio de aprovação de empréstimos com Random Forest."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .avaliacao import (
    baseline_maioria,
    melhor_limiar_por_f1,
    metricas,
    metricas_por_grupo,
    tabela_limiares,
)
from .dados import (
    ARQUIVO_PADRAO,
    PREDITORAS,
    anomalias,
    carregar,
    resumo,
    resumo_inadimplencia,
    taxa_aprovacao,
)
from .features import matriz
from .graficos import gerar_todas
from .modelo import (
    SEMENTE,
    Busca,
    Resultado,
    buscar_hiperparametros,
    dividir,
    importancia_impureza,
    importancia_permutacao,
    treinar_final,
)
from .perfil import (
    correlacoes,
    descritivas_por_classe,
    faixas_percentual_renda,
    taxas_categoricas,
)

CAMINHO_PADRAO = ARQUIVO_PADRAO


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _fixo(valor: float, casas: int = 4) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float, casas: int = 2) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def _decimal(valor: float, casas: int = 2) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def _pontos_percentuais(valor: float) -> str:
    return f"{valor * 100:.2f} pontos percentuais".replace(".", ",")


def _valor_param(coluna: str, valor: object) -> str:
    ausente = valor is None or (isinstance(valor, float) and math.isnan(valor))
    if coluna == "profundidade":
        return "sem limite" if ausente else str(int(float(valor)))
    if coluna == "peso_classes":
        return "sem peso" if ausente else str(valor)
    if isinstance(valor, float):
        return _fixo(valor, 2)
    return str(valor)


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _caminho_relativo(caminho: Path, base: Path) -> str:
    return os.path.relpath(caminho.resolve(), base.resolve()).replace("\\", "/")


def _json_limpo(valor: object) -> object:
    if isinstance(valor, dict):
        return {str(chave): _json_limpo(item) for chave, item in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_json_limpo(item) for item in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return None if math.isnan(float(valor)) or math.isinf(float(valor)) else float(valor)
    if isinstance(valor, (np.bool_,)):
        return bool(valor)
    return valor


def _salvar_extras(
    pasta: Path,
    base: pd.DataFrame,
    busca: Busca,
    resultado: Resultado,
    metricas_teste: dict[str, float],
    piso: dict[str, float],
    limiares: pd.DataFrame,
    impureza: pd.Series,
    permutacao: pd.DataFrame,
    por_inadimplencia: pd.DataFrame,
    por_genero: pd.DataFrame,
    melhor_limiar: dict[str, float],
) -> dict[str, Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_busca = pasta / "busca_hiperparametros.csv"
    caminho_impureza = pasta / "importancias_impureza.csv"
    caminho_permutacao = pasta / "importancias.csv"
    caminho_limiares = pasta / "limiares.csv"
    caminho_grupos = pasta / "metricas_por_grupo.csv"
    caminho_metricas = pasta / "metricas.json"

    busca.tabela.to_csv(caminho_busca, index=False)
    impureza.rename("importancia").to_csv(caminho_impureza, header=True)
    permutacao.to_csv(caminho_permutacao)
    limiares.to_csv(caminho_limiares, index=False)

    grupos = pd.concat(
        [
            por_inadimplencia.assign(variavel="previous_loan_defaults_on_file"),
            por_genero.assign(variavel="person_gender"),
        ],
        ignore_index=True,
    )
    colunas_grupo = ["variavel", "grupo"] + [
        coluna for coluna in grupos.columns if coluna not in {"variavel", "grupo"}
    ]
    grupos[colunas_grupo].to_csv(caminho_grupos, index=False)

    conteudo = {
        "dados": {
            "arquivo": ARQUIVO_PADRAO,
            "resumo": resumo(base),
            "taxa_aprovacao": taxa_aprovacao(base),
            "inadimplencia_anterior": resumo_inadimplencia(base),
            "anomalias": anomalias(base),
            "preditores": PREDITORAS,
        },
        "modelo": {
            "resultado": asdict(resultado),
            "busca_cv": {
                "parametros_vencedores": busca.parametros,
                "f1_cv": busca.f1_cv,
                "desvio_f1_cv": busca.desvio_f1_cv,
                "candidatos_avaliados": len(busca.tabela),
                "folds": 5,
                "semente": SEMENTE,
            },
        },
        "avaliacao_teste": {
            "metricas": metricas_teste,
            "baseline_maioria": piso,
            "melhor_limiar_por_f1_diagnostico": melhor_limiar,
            "metricas_por_grupo": grupos[colunas_grupo].to_dict(orient="records"),
        },
        "importancias": {
            "impureza_top": impureza.head(15).to_dict(),
            "permutacao": permutacao.reset_index(names="variavel").to_dict(orient="records"),
        },
        "nota": (
            "Base sintética (SMOTENC) derivada do Credit Risk dataset; os números "
            "descrevem este dataset e não devem ser generalizados sem validação externa. "
            "O limiar 0,5 foi mantido; o melhor limiar por F1 no teste é diagnóstico."
        ),
    }
    caminho_metricas.write_text(
        json.dumps(_json_limpo(conteudo), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "busca": caminho_busca,
        "impureza": caminho_impureza,
        "permutacao": caminho_permutacao,
        "limiares": caminho_limiares,
        "grupos": caminho_grupos,
        "metricas": caminho_metricas,
    }


def gerar_relatorio(
    destino: str | Path = "reports/relatorio.md",
    pasta_figuras: str | Path | None = "reports/figuras",
    dados: str | Path = CAMINHO_PADRAO,
    grade: dict[str, list[object]] | None = None,
    n_jobs: int = -1,
    figuras: bool = True,
    salvar_extras: bool = True,
    repeticoes_permutacao: int = 5,
    n_estimators: int = 200,
) -> Path:
    """Treina, avalia e grava o relatório Markdown (e artefatos opcionais)."""
    destino = Path(destino)
    base = carregar(dados)
    info = resumo(base)
    regra = resumo_inadimplencia(base)
    anom = anomalias(base)
    taxa = taxa_aprovacao(base)

    corr = correlacoes(base)
    descritivas = descritivas_por_classe(base)
    taxas = taxas_categoricas(base)
    faixas = faixas_percentual_renda(base)

    busca = buscar_hiperparametros(
        base,
        grade=grade,
        n_jobs=n_jobs,
        n_estimators=n_estimators,
    )
    modelo, resultado = treinar_final(
        base,
        max_depth=busca.melhor_max_depth,
        min_samples_leaf=busca.melhor_min_samples_leaf,
        max_features=busca.melhor_max_features,
        class_weight=busca.melhor_class_weight,
        n_estimators=n_estimators,
    )

    treino, teste = dividir(base)
    X_teste, y_teste = matriz(teste)
    y_array = y_teste.to_numpy()
    probabilidade = modelo.predict_proba(X_teste)[:, 1]
    metricas_teste = metricas(y_array, probabilidade, 0.5)
    piso = baseline_maioria(y_array)
    limiares = tabela_limiares(y_array, probabilidade)
    melhor_limiar = melhor_limiar_por_f1(y_array, probabilidade)
    por_inadimplencia = metricas_por_grupo(
        y_array, probabilidade, teste["previous_loan_defaults_on_file"].to_numpy()
    )
    por_genero = metricas_por_grupo(y_array, probabilidade, teste["person_gender"].to_numpy())

    impureza = importancia_impureza(modelo)
    permutacao = importancia_permutacao(
        modelo,
        X_teste,
        y_teste,
        scoring="roc_auc",
        n_repeats=repeticoes_permutacao,
        semente=SEMENTE,
        n_jobs=n_jobs,
    )

    figuras_salvas: dict[str, Path] = {}
    if figuras and pasta_figuras is not None:
        figuras_salvas = gerar_todas(
            base=base,
            y_teste=y_array,
            probabilidade=probabilidade,
            tabela_limiares=limiares,
            impureza=impureza,
            permutacao=permutacao,
            pasta=Path(pasta_figuras),
            limiar=resultado.limiar,
        )

    extras: dict[str, Path] = {}
    if salvar_extras:
        extras = _salvar_extras(
            destino.parent,
            base=base,
            busca=busca,
            resultado=resultado,
            metricas_teste=metricas_teste,
            piso=piso,
            limiares=limiares,
            impureza=impureza,
            permutacao=permutacao,
            por_inadimplencia=por_inadimplencia,
            por_genero=por_genero,
            melhor_limiar=melhor_limiar,
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação de aprovação de empréstimos com Random Forest\n")
    adicionar(
        "Modelo de classificação binária para prever `loan_status` (1 = empréstimo aprovado, "
        "0 = rejeitado) no [Loan Approval Classification Dataset]"
        "(https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data/data), "
        "com 45.000 registros e as 13 variáveis preditoras exigidas pelo desafio. "
        "Desafio da jornada de IA da [Rocketseat]"
        "(https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-random-forest"
        "?module_slug=desafio-random-forest).\n"
    )

    # ------------------------------------------------------------------ Resumo
    no_teste = por_inadimplencia.set_index("grupo")
    linha_no = no_teste.loc["No"] if "No" in no_teste.index else None
    linha_yes = no_teste.loc["Yes"] if "Yes" in no_teste.index else None
    if linha_no is not None:
        acuracia_no = _pct(linha_no["acuracia"])
        auc_no = _fixo(linha_no["roc_auc"])
        f1_no = _fixo(linha_no["f1"])
        pr_auc_no = _fixo(linha_no["pr_auc"])
        resumo_no = (
            f"no subconjunto sem inadimplência anterior (`No`), a acurácia cai para "
            f"{acuracia_no} e o ROC-AUC para {auc_no}; F1 ({f1_no}) e PR-AUC ({pr_auc_no}) "
            "não mudam, porque todos os aprovados estão nesse grupo e o grupo `Yes` só "
            "acrescenta verdadeiros negativos"
        )
    else:
        acuracia_no = "n/d"
        auc_no = "n/d"
        f1_no = "n/d"
        pr_auc_no = "n/d"
        resumo_no = "não há subconjunto `No` no teste"
    if linha_yes is not None:
        pct_acerto_yes = _pct(linha_yes["especificidade"])
        resumo_yes = (
            f"todos os {_milhar(linha_yes['registros'])} registros `Yes` do teste têm "
            f"classe real rejeitado e o modelo rejeita corretamente {pct_acerto_yes} deles"
        )
    else:
        resumo_yes = "não há subconjunto `Yes` no teste"
    dif_percentual = _fixo(anom["maior_diferenca_percentual_renda"], 2)

    adicionar("## Resumo executivo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                [
                    "Base",
                    f"{_milhar(info['registros'])} registros "
                    f"({_milhar(len(treino))} treino / {_milhar(len(teste))} teste), "
                    f"{info['preditores']} preditoras + alvo",
                ],
                [
                    "Taxa de aprovação",
                    f"{_pct(taxa)} ({_milhar(info['aprovados'])} aprovados / "
                    f"{_milhar(info['rejeitados'])} rejeitados)",
                ],
                [
                    "Random Forest escolhido",
                    f"{resultado.n_estimators} árvores; profundidade "
                    f"{_valor_param('profundidade', resultado.max_depth)}; mínimo de "
                    f"{resultado.min_samples_leaf} por folha; max_features "
                    f"{_valor_param('max_features', resultado.max_features)}; peso "
                    f"{_valor_param('peso_classes', resultado.class_weight)}",
                ],
                [
                    "F1 da classe aprovado (validação cruzada 5-fold)",
                    f"{_fixo(busca.f1_cv)} ± {_fixo(busca.desvio_f1_cv)}",
                ],
                [
                    "F1 da classe aprovado (teste, limiar 0,50)",
                    f"**{_fixo(resultado.f1)}**",
                ],
                ["Acurácia (teste)", _pct(resultado.acuracia)],
                ["Acurácia balanceada (teste)", _pct(resultado.acuracia_balanceada)],
                [
                    "Revocação / especificidade (teste)",
                    f"{_pct(resultado.revocacao)} / {_pct(resultado.especificidade)}",
                ],
                ["Precisão da classe aprovado (teste)", _pct(resultado.precisao)],
                [
                    "ROC-AUC / PR-AUC (teste)",
                    f"{_fixo(resultado.roc_auc)} / {_fixo(resultado.pr_auc)}",
                ],
                [
                    "Matriz de confusão (teste)",
                    f"TP={_milhar(resultado.tp)} · FP={_milhar(resultado.fp)} · "
                    f"TN={_milhar(resultado.tn)} · FN={_milhar(resultado.fn)}",
                ],
                [
                    "Baseline 'rejeitar todos'",
                    f"acurácia {_pct(piso['acuracia'])}, F1 {_fixo(piso['f1'])}, "
                    f"revocação {_pct(piso['revocacao'])}",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado que muda a leitura:** o dataset é sintético (gerado com SMOTENC a partir "
        "do Credit Risk dataset) e tem uma regra determinística: "
        f"{_milhar(regra['yes_total'])} registros ({_pct(regra['yes_total'] / len(base))}) "
        "com `previous_loan_defaults_on_file = Yes` e "
        f"{_milhar(regra['yes_aprovados'])} deles aprovados. O modelo aprende essa regra; "
        f"{resumo_yes}. Por isso as métricas globais são infladas pela regra: {resumo_no}. "
        "Além disso, `loan_percent_income` é essencialmente `loan_amnt / person_income` "
        f"arredondado (diferença máxima de {dif_percentual}), então parte da informação está "
        "duplicada em duas colunas.\n"
    )

    # ------------------------------------------------------- Dados e qualidade
    adicionar("## 1. Dados e qualidade\n")
    adicionar(
        _tabela(
            ["Item", "Valor"],
            [
                ["Arquivo", f"`{ARQUIVO_PADRAO}`"],
                ["Dimensões", f"{_milhar(info['registros'])} × {info['colunas']} colunas"],
                ["Valores ausentes", _milhar(info["nulos"])],
                ["Duplicatas", _milhar(info["duplicados"])],
                [
                    "Classes",
                    f"rejeitado (0): {_milhar(info['rejeitados'])} "
                    f"({_pct(1 - taxa)}); aprovado (1): {_milhar(info['aprovados'])} "
                    f"({_pct(taxa)})",
                ],
                [
                    "Inadimplência anterior (`Yes` / `No`)",
                    f"{_milhar(regra['yes_total'])} ({_pct(regra['yes_total'] / len(base))}, "
                    f"taxa de aprovação {_pct(regra['yes_taxa'])}) / "
                    f"{_milhar(regra['no_total'])} ({_pct(regra['no_total'] / len(base))}, "
                    f"taxa de aprovação {_pct(regra['no_taxa'])})",
                ],
                [
                    "Idade acima de 100 anos",
                    f"{_milhar(anom['idade_acima_de_100'])} registros (máxima: "
                    f"{_milhar(anom['idade_maxima'])} anos)",
                ],
                [
                    "Renda anual acima de R$ 1 milhão",
                    f"{_milhar(anom['renda_acima_de_1_milhao'])} registros (máxima: "
                    f"R$ {_decimal(anom['renda_maxima'])})",
                ],
                [
                    "Experiência profissional > idade − 14",
                    _milhar(anom["experiencia_incompativel"]),
                ],
                [
                    "Histórico de crédito > idade − 18",
                    f"{_milhar(anom['historico_incompativel'])} registros",
                ],
                [
                    "`loan_percent_income` divergente de `loan_amnt / person_income`",
                    f"{_milhar(anom['percentual_renda_divergente'])} registros "
                    f"(maior diferença: {dif_percentual} pontos)",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "A limpeza foi mínima e documentada: não há nulos nem duplicatas; tipos foram "
        "padronizados (`person_age` e `cb_person_cred_hist_length` viraram inteiros) e "
        "domínios foram validados. As anomalias foram **mantidas**: o Random Forest é robusto "
        "a outliers por usar cortes e removê-las exigiria critérios arbitrários. Elas são "
        "sinal de que a base é sintética e devem entrar nas limitações, não no descarte "
        "silencioso.\n"
    )

    # ------------------------------------------------------------- EDA
    adicionar("## 2. Análise exploratória\n")
    adicionar(
        f"A classe positiva é minoria ({_pct(taxa)} de aprovados). Por isso a acurácia bruta "
        f"engana: rejeitar todos já acerta {_pct(piso['acuracia'])}. As figuras "
        "`figuras/01_balanceamento.png` e `figuras/02_distribuicoes_por_classe.png` mostram o "
        "desequilíbrio e as distribuições das principais numéricas.\n"
    )
    linhas_corr = [[nome, _fixo(float(valor), 4)] for nome, valor in corr.items()]
    adicionar("### 2.1 Numéricas: correlação com aprovação e médias por classe\n")
    adicionar(_tabela(["Variável", "Correlação com loan_status"], linhas_corr))
    adicionar("")
    linhas_desc = [
        [
            nome,
            _decimal(row["media_rejeitado"]),
            _decimal(row["media_aprovado"]),
            _pct(row["diferenca_relativa"]),
        ]
        for nome, row in descritivas.iterrows()
    ]
    adicionar(
        _tabela(
            ["Variável", "Média rejeitado", "Média aprovado", "Diferença relativa"],
            linhas_desc,
        )
    )
    adicionar("")
    adicionar(
        "As maiores correlações positivas são `loan_percent_income` e `loan_int_rate`. "
        "`loan_percent_income` é derivada de `loan_amnt / person_income`, então `loan_amnt`, "
        "`person_income` e `loan_percent_income` carregam parte da mesma informação. As "
        "associações positivas entre taxa de juros/comprometimento e `loan_status = 1` são "
        "contraintuitivas para uma leitura de crédito — outro indício de que o dataset "
        "sintético não reproduz causalidade de aprovação. As demais numéricas têm correlação "
        "linear fraca.\n"
    )
    adicionar("### 2.2 Categóricas: taxa de aprovação por grupo\n")
    linhas_cat: list[list[str]] = []
    for coluna, tabela in taxas.items():
        for categoria, row in tabela.iterrows():
            linhas_cat.append(
                [
                    f"`{coluna}`",
                    str(categoria),
                    _milhar(row["registros"]),
                    _milhar(row["aprovados"]),
                    _pct(row["taxa"]),
                ]
            )
    adicionar(_tabela(["Variável", "Categoria", "Registros", "Aprovados", "Taxa"], linhas_cat))
    adicionar("")
    adicionar(
        "O grupo `previous_loan_defaults_on_file = Yes` tem taxa de aprovação "
        f"{_pct(regra['yes_taxa'])}; `No` tem {_pct(regra['no_taxa'])}. É a separação mais "
        "forte da base e será a primeira divisão aprendida pela floresta. A figura "
        "`figuras/03_taxas_por_categoria.png` resume as taxas por categoria e por faixa de "
        "comprometimento da renda.\n"
    )
    adicionar("### 2.3 Comprometimento da renda\n")
    linhas_faixas = [
        [str(indice), _milhar(row["registros"]), _pct(row["taxa"])]
        for indice, row in faixas.iterrows()
    ]
    adicionar(
        _tabela(
            ["Faixa de loan_percent_income", "Registros", "Taxa de aprovação"],
            linhas_faixas,
        )
    )
    adicionar("")
    if len(faixas):
        primeira = faixas.iloc[0]
        ultima = faixas.iloc[-1]
        adicionar(
            f"Na menor faixa ({faixas.index[0]}), a taxa é {_pct(primeira['taxa'])}; "
            f"na maior ({faixas.index[-1]}), é {_pct(ultima['taxa'])}. A relação não é "
            "monotônica em toda a extensão, mas o comprometimento da renda concentra o "
            "sinal numérico mais forte (correlação "
            f"{_fixo(float(corr['loan_percent_income']), 4)}).\n"
        )

    # -------------------------------------------------------- Metodologia
    adicionar("## 3. Preparação e metodologia\n")
    adicionar(
        "\n".join(
            [
                f"- **Preditores:** as {len(PREDITORAS)} variáveis do enunciado — "
                f"{len([c for c in PREDITORAS if c in descritivas.index])} numéricas e 5 "
                "categóricas. Nenhuma variável foi descartada; `person_gender` e "
                "`person_education` entram por exigência do desafio, embora tenham pouco sinal.",
                "- **Pré-processamento:** numéricas passam direto (árvore não precisa de "
                "padronização); categóricas viram one-hot com a primeira categoria como "
                "referência e `handle_unknown='ignore'`. Total: 22 colunas de entrada.",
                "- **Sem vazamento:** `loan_percent_income` já vem no CSV, não foi recalculada; "
                "o alvo nunca entra em X; o conjunto de teste não participa da busca.",
                f"- **Divisão:** holdout estratificado {int((1 - 0.2) * 100)}% treino / "
                f"{int(0.2 * 100)}% teste (`random_state={SEMENTE}`). A validação cruzada é "
                "5-fold estratificada dentro do treino.",
                "- **Busca de hiperparâmetros:** `GridSearchCV` com 36 combinações, "
                "200 árvores por floresta, otimizando **F1 da classe aprovado** (a minoria). "
                "Grade: `max_depth ∈ {None, 12, 24}`, `min_samples_leaf ∈ {1, 5, 10}`, "
                "`max_features ∈ {'sqrt', 0.5}`, `class_weight ∈ {None, 'balanced'}`.",
                "- **Métrica de seleção:** F1 da classe 1 evita premiar o modelo apenas por "
                "acertar rejeitados. Também são reportados acurácia, acurácia balanceada, "
                "precisão, revocação, especificidade, ROC-AUC e PR-AUC.",
                "- **Avaliação final:** uma única passada no teste, limiar 0,5. A tabela de "
                "limiares e o melhor limiar por F1 no teste são diagnóstico, não critério de "
                "escolha do modelo — em produção o limiar depende de custos de negócio.",
                "- **Interpretabilidade:** importância por impureza (treino) e por permutação "
                "(ROC-AUC no teste), esta última agrupada nas 13 colunas originais.",
                "- **Baseline:** política de rejeitar todos, para dimensionar o ganho real.",
            ]
        )
        + "\n"
    )

    # -------------------------------------------------- Resultados validação
    adicionar("## 4. Seleção do modelo (validação cruzada)\n")
    linhas_grade = []
    for _, row in busca.tabela.head(10).iterrows():
        linhas_grade.append(
            [
                str(int(row["posicao"])),
                _valor_param("profundidade", row["profundidade"]),
                str(int(row["folhas_minimas"])),
                _valor_param("max_features", row["max_features"]),
                _valor_param("peso_classes", row["peso_classes"]),
                _fixo(row["f1_cv"], 4),
                _fixo(row["desvio"], 4),
                _fixo(row["tempo_medio_treino_s"], 2),
            ]
        )
    adicionar(
        _tabela(
            [
                "Posição",
                "Profundidade",
                "Folhas mín.",
                "max_features",
                "Peso",
                "F1 CV",
                "Desvio",
                "Tempo médio (s)",
            ],
            linhas_grade,
        )
    )
    adicionar("")
    adicionar(
        f"Melhor combinação: profundidade "
        f"{_valor_param('profundidade', busca.melhor_max_depth)}, mínimo de "
        f"{busca.melhor_min_samples_leaf} por folha, `max_features="
        f"{_valor_param('max_features', busca.melhor_max_features)}`, "
        f"`class_weight={_valor_param('peso_classes', busca.melhor_class_weight)}`. "
        f"F1 de validação cruzada: **{_fixo(busca.f1_cv)} ± {_fixo(busca.desvio_f1_cv)}** "
        f"({len(busca.tabela)} candidatos; tabela completa em "
        "`reports/busca_hiperparametros.csv`).\n"
    )
    adicionar(
        "A busca mostrou que `max_features=0.5` e `class_weight='balanced'` ajudam o F1 da "
        "classe aprovado; profundidade irrestrita (ou 24) e `min_samples_leaf=1` dominam "
        "porque a base tem 36.000 exemplos de treino e o ensemble controla a variância. "
        "O desvio entre folds é pequeno, mas a diferença entre os primeiros colocados "
        "também é pequena — não há razão para tratar o vencedor como único modelo viável.\n"
    )

    # ---------------------------------------------------- Avaliação final
    adicionar("## 5. Avaliação final no conjunto de teste\n")
    linhas_metricas = [
        ["Acurácia", _pct(resultado.acuracia), _pct(piso["acuracia"])],
        [
            "Acurácia balanceada",
            _pct(resultado.acuracia_balanceada),
            _pct(piso["acuracia_balanceada"]),
        ],
        ["Precisão (classe aprovado)", _pct(resultado.precisao), _pct(piso["precisao"])],
        ["Revocação (classe aprovado)", _pct(resultado.revocacao), _pct(piso["revocacao"])],
        [
            "Especificidade (classe rejeitado)",
            _pct(resultado.especificidade),
            _pct(piso["especificidade"]),
        ],
        ["F1 (classe aprovado)", _fixo(resultado.f1), _fixo(piso["f1"])],
        ["ROC-AUC", _fixo(resultado.roc_auc), _fixo(piso["roc_auc"])],
        ["PR-AUC", _fixo(resultado.pr_auc), _fixo(piso["pr_auc"])],
    ]
    adicionar(
        _tabela(
            ["Métrica", "Random Forest (teste, limiar 0,50)", "Baseline: rejeitar todos"],
            linhas_metricas,
        )
    )
    adicionar("")
    adicionar(
        _tabela(
            ["Real \\ Previsto", "Rejeitado (0)", "Aprovado (1)", "Total real"],
            [
                [
                    "Rejeitado (0)",
                    f"TN = {_milhar(resultado.tn)}",
                    f"FP = {_milhar(resultado.fp)}",
                    _milhar(resultado.tn + resultado.fp),
                ],
                [
                    "Aprovado (1)",
                    f"FN = {_milhar(resultado.fn)}",
                    f"TP = {_milhar(resultado.tp)}",
                    _milhar(resultado.tp + resultado.fn),
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        f"O modelo acerta {_pct(resultado.acuracia)} dos {_milhar(len(teste))} casos do teste "
        f"e reconhece {_pct(resultado.revocacao)} dos aprovados, com precisão de "
        f"{_pct(resultado.precisao)}. A acurácia supera o baseline em "
        f"{_pontos_percentuais(resultado.acuracia - piso['acuracia'])}, mas o ganho "
        "relevante é no F1: o baseline tem F1 zero porque nunca aprova ninguém. "
        f"Os erros são {_milhar(resultado.fn)} falsos negativos (aprovados rejeitados) e "
        f"{_milhar(resultado.fp)} falsos positivos (rejeitados aprovados).\n"
    )
    adicionar("### 5.1 Curvas e trade-off de limiar\n")
    adicionar(
        f"As curvas ROC e precisão-revocação estão em `figuras/05_curvas_roc_pr.png` e a "
        "matriz de confusão em `figuras/06_matriz_confusao.png`. O limiar que maximiza F1 "
        f"neste teste é {_fixo(melhor_limiar['limiar'], 2)} (F1 {_fixo(melhor_limiar['f1'])}, "
        f"revocação {_pct(melhor_limiar['revocacao'])}, precisão "
        f"{_pct(melhor_limiar['precisao'])}), apenas como diagnóstico descritivo; o modelo "
        "avaliado usa 0,50 de forma consistente com a validação cruzada. A figura "
        "`figuras/07_metricas_por_limiar.png` mostra o trade-off completo.\n"
    )
    limiares_exibir = limiares[limiares["limiar"].isin([0.30, 0.40, 0.50, 0.60, 0.70])]
    linhas_lim = [
        [
            _fixo(row["limiar"], 2),
            _pct(row["revocacao"]),
            _pct(row["especificidade"]),
            _pct(row["precisao"]),
            _fixo(row["f1"], 4),
            _pct(row["taxa_aprovados_prevista"]),
        ]
        for _, row in limiares_exibir.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Limiar",
                "Revocação",
                "Especificidade",
                "Precisão",
                "F1",
                "Aprovações previstas",
            ],
            linhas_lim,
        )
    )
    adicionar("")

    # ---------------------------------------------------- Interpretação
    adicionar("## 6. Interpretação do modelo\n")
    adicionar("### 6.1 Importância das variáveis\n")
    linhas_imp = [[str(nome), _fixo(float(valor), 4)] for nome, valor in impureza.head(10).items()]
    adicionar(_tabela(["Feature codificada", "Importância por impureza"], linhas_imp))
    adicionar("")
    linhas_perm = [
        [str(nome), _fixo(float(row["importancia"]), 4), _fixo(float(row["desvio"]), 4)]
        for nome, row in permutacao.iterrows()
    ]
    adicionar(_tabela(["Variável original", "Queda média no ROC-AUC", "Desvio"], linhas_perm))
    adicionar("")
    top_perm = ", ".join(
        f"`{nome}` ({_fixo(float(valor), 4)})"
        for nome, valor in permutacao["importancia"].head(4).items()
    )
    adicionar(
        "A figura `figuras/08_importancias.png` compara as duas visões. Na impureza, "
        f"`previous_loan_defaults_on_file` aparece no topo; na permutação, as variáveis que "
        f"mais derrubam o ROC-AUC ao serem embaralhadas são: {top_perm}. A importância por "
        "impureza é calculada no treino e favorece variáveis contínuas com muitos cortes; "
        "a permutação mede contribuição preditiva no teste e é mais adequada para concluir. "
        "A redundância entre `loan_amnt`, `person_income` e `loan_percent_income` divide "
        "importância entre elas, mas não invalida a conclusão de que o histórico de "
        "inadimplência domina.\n"
    )
    adicionar("### 6.2 O que o modelo aprendeu além da regra\n")
    linhas_grupo = [
        [
            str(row["grupo"]),
            _milhar(row["registros"]),
            _pct(row["taxa_real_aprovacao"]),
            _pct(row["revocacao"]),
            _pct(row["especificidade"]),
            _pct(row["precisao"]),
            _fixo(row["f1"], 4),
            _fixo(row["acuracia"], 4),
            _fixo(row["roc_auc"], 4),
        ]
        for _, row in por_inadimplencia.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Grupo",
                "Registros",
                "Taxa real",
                "Revocação",
                "Especificidade",
                "Precisão",
                "F1",
                "Acurácia",
                "ROC-AUC",
            ],
            linhas_grupo,
        )
    )
    adicionar("")
    adicionar(
        "O grupo `Yes` tem apenas rejeitados, então ROC-AUC, precisão, revocação e F1 da "
        "classe aprovado não são definidos (`n/d`); a floresta rejeita todos e acerta a "
        f"classe local. Já no grupo `No`, onde há as duas classes, a acurácia cai para "
        f"{acuracia_no} e o ROC-AUC para {auc_no}; F1 ({f1_no}) e PR-AUC ({pr_auc_no}) "
        "permanecem iguais aos globais porque todos os aprovados estão no grupo `No` e o "
        "grupo `Yes` contribui apenas com verdadeiros negativos. Essa comparação é a "
        "leitura honesta do que o Random Forest agrega: a regra de inadimplência já resolve "
        "metade da base; o modelo ordena o restante usando taxa de juros, comprometimento "
        "da renda, renda e algumas categóricas.\n"
    )
    adicionar("### 6.3 Gênero e fairness\n")
    linhas_genero = [
        [
            str(row["grupo"]),
            _milhar(row["registros"]),
            _pct(row["taxa_real_aprovacao"]),
            _pct(row["revocacao"]),
            _pct(row["especificidade"]),
            _pct(row["precisao"]),
            _fixo(row["f1"], 4),
            _fixo(row["roc_auc"], 4),
        ]
        for _, row in por_genero.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Gênero",
                "Registros",
                "Taxa real",
                "Revocação",
                "Especificidade",
                "Precisão",
                "F1",
                "ROC-AUC",
            ],
            linhas_genero,
        )
    )
    adicionar("")
    adicionar(
        "As taxas reais de aprovação por gênero são próximas e `person_gender` tem "
        "importância baixa, mas isso não é um teste de justiça: a base é sintética, não há "
        "interseccionalidade nem análise de impacto adverso, e usar gênero como preditor em "
        "crédito é juridicamente sensível. O modelo atende ao enunciado, não a um parecer "
        "regulatório.\n"
    )

    # ---------------------------------------------------- Limitações
    adicionar("## 7. Limitações e recomendações\n")
    adicionar(
        "\n".join(
            [
                "- **Dados sintéticos:** o Kaggle informa que o dataset foi gerado com "
                "SMOTENC a partir do Credit Risk dataset. Relações como idade de 144 anos, "
                "renda de milhões e associações contraintuitivas entre juros e aprovação "
                "são artefatos. Os números não devem ser generalizados para crédito real.",
                "- **Validação única:** um único split aleatório estratificado; não há "
                "validação temporal nem externa. Em produção, treine no passado e teste no "
                "futuro, com monitoramento de drift.",
                "- **Regra determinística:** `previous_loan_defaults_on_file = Yes` implica "
                "rejeição em 100% da base. O modelo pode estar apenas memorizando uma "
                "política do gerador, não um efeito causal.",
                "- **Redundância:** `loan_percent_income` é `loan_amnt / person_income` "
                "arredondado; manter as duas colunas atende ao enunciado, mas a importância "
                "fica dividida e há multicolinearidade.",
                "- **Vazamento potencial em produção:** `loan_int_rate` pode ser definida "
                "durante a análise de crédito, depois da decisão; se não estiver disponível "
                "no momento da triagem, o modelo não pode usá-la. O mesmo vale para qualquer "
                "variável preenchida somente após a decisão.",
                "- **Limiar 0,5 não é decisão de negócio:** sem custos de FN (negar crédito "
                "a quem pagaria) e FP (aprovar risco), o limiar é apenas um padrão técnico. "
                "Calibre probabilidades (Platt/isotônica) e escolha o limiar por custo ou "
                "capacidade operacional.",
                "- **Fairness:** incluir gênero e escolaridade pode gerar discriminação; "
                "exige auditoria jurídica e de impacto. O enunciado pede as 13 variáveis, "
                "mas um modelo de produção deve justificar cada preditor.",
                "- **Próximos passos:** comparar com baselines lineares e boosting, "
                "calibração de probabilidades, validação temporal, teste de estabilidade e "
                "explicabilidade local (SHAP) para decisões individuais.\n",
            ]
        )
    )

    # ---------------------------------------------------- Reprodutibilidade
    adicionar("## 8. Reprodutibilidade\n")
    adicionar(
        "```bash\n"
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        'pip install -e ".[dev,notebook]"\n'
        "emprestimo resumo\n"
        "emprestimo treinar\n"
        "emprestimo relatorio\n"
        "emprestimo prever --idade 28 --genero female --escolaridade Bachelor "
        "--renda 65000 --experiencia 4 --moradia RENT --valor-emprestimo 12000 "
        "--finalidade EDUCATION --taxa-juros 11.5 --percentual-renda 0.18 "
        "--historico-credito 4 --pontuacao-credito 680 --inadimplencia No\n"
        "pytest\n"
        "ruff check .\n"
        "```\n"
    )
    adicionar(
        "Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, "
        "`reports/busca_hiperparametros.csv`, `reports/importancias.csv`, "
        "`reports/importancias_impureza.csv`, `reports/limiares.csv`, "
        "`reports/metricas_por_grupo.csv` e `reports/figuras/` (8 PNGs). "
        "O modelo treinado é salvo em `models/` por `emprestimo treinar`.\n"
    )

    # ---------------------------------------------------- Conclusão
    adicionar("## 9. Conclusão\n")
    adicionar(
        f"O Random Forest com 13 variáveis atinge F1 {_fixo(resultado.f1)} e ROC-AUC "
        f"{_fixo(resultado.roc_auc)} no teste, bem acima do baseline de rejeitar todos "
        f"(acurácia {_pct(piso['acuracia'])}, F1 {_fixo(piso['f1'])}; o modelo acrescenta "
        f"{_pontos_percentuais(resultado.acuracia - piso['acuracia'])} de acurácia). "
        "O resultado deve ser lido em camadas: "
        "a regra de inadimplência anterior explica metade da base e infla as métricas "
        "globais; no grupo sem inadimplência, a acurácia cai para "
        f"{acuracia_no} e o ROC-AUC para {auc_no}. "
        "Como exercício de classificação no dataset do desafio, o pipeline está completo, "
        "reprodutível e honesto sobre o que aprendeu; como modelo de crédito real, ainda "
        "precisa de dados não sintéticos, validação temporal, auditoria de fairness e "
        "limiar baseado em custo.\n"
    )

    if figuras_salvas:
        adicionar("## Figuras\n")
        for chave, caminho in figuras_salvas.items():
            relativo = _caminho_relativo(caminho, destino.parent)
            adicionar(f"### {chave}\n")
            adicionar(f"![{chave}]({relativo})\n")
    elif not figuras:
        adicionar("## Figuras\n")
        adicionar("Figuras não geradas nesta execução (`figuras=False`).\n")

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes), encoding="utf-8")
    if extras:
        # Mantém o retorno simples (Path) e deixa os artefatos no diretório do relatório.
        pass
    return destino
