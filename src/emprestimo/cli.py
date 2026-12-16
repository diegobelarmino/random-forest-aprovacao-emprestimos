"""Linha de comando do classificador de aprovação de empréstimos."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .dados import (
    ARQUIVO_PADRAO,
    CATEGORIAS_VALIDAS,
    anomalias,
    carregar,
    resumo,
    resumo_inadimplencia,
    taxa_aprovacao,
)
from .features import montar_linha
from .modelo import buscar_hiperparametros, treinar_final
from .persistencia import PASTA_PADRAO, carregar_modelo, salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    info = resumo(base)
    regra = resumo_inadimplencia(base)
    anom = anomalias(base)

    print(f"registros:          {_milhar(info['registros'])}")
    print(f"variaveis:          {info['preditores']} preditoras + loan_status")
    print(f"aprovados (1):      {_milhar(info['aprovados'])} ({_pct(taxa_aprovacao(base))})")
    print(f"rejeitados (0):     {_milhar(info['rejeitados'])} ({_pct(1 - taxa_aprovacao(base))})")
    print(f"nulos / duplicatas: {info['nulos']} / {info['duplicados']}")
    print(
        "inadimplencia Yes:  "
        f"{_milhar(regra['yes_total'])} registros, taxa de aprovacao {_pct(regra['yes_taxa'])}"
    )
    print(
        "inadimplencia No:   "
        f"{_milhar(regra['no_total'])} registros, taxa de aprovacao {_pct(regra['no_taxa'])}"
    )
    print(
        "anomalias mantidas: "
        f"idade>100={anom['idade_acima_de_100']} "
        f"(max={anom['idade_maxima']}), "
        f"renda>1mi={anom['renda_acima_de_1_milhao']}, "
        f"historico>idade-18={anom['historico_incompativel']}"
    )
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    pasta_figuras = None if args.sem_figuras else args.figuras
    destino = gerar_relatorio(
        args.saida,
        pasta_figuras,
        dados=args.dados,
        n_jobs=args.n_jobs,
    )
    print(f"relatorio: {destino}")
    if pasta_figuras is not None:
        print(f"figuras:   {pasta_figuras}")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    busca = buscar_hiperparametros(base, n_jobs=args.n_jobs)
    modelo, resultado = treinar_final(
        base,
        max_depth=busca.melhor_max_depth,
        min_samples_leaf=busca.melhor_min_samples_leaf,
        max_features=busca.melhor_max_features,
        class_weight=busca.melhor_class_weight,
    )
    caminho_modelo, caminho_card = salvar_modelo(modelo, resultado, args.saida)
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(f"F1 CV (5-fold):  {busca.f1_cv:.4f}")
    print(f"F1 (teste):      {resultado.f1:.4f}")
    print(f"ROC-AUC (teste): {resultado.roc_auc:.4f}")
    print(f"limiar:          {resultado.limiar:.2f}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    modelo, card = carregar_modelo(args.modelo)
    entrada = {
        "person_age": args.idade,
        "person_gender": args.genero,
        "person_education": args.escolaridade,
        "person_income": args.renda,
        "person_emp_exp": args.experiencia,
        "person_home_ownership": args.moradia,
        "loan_amnt": args.valor_emprestimo,
        "loan_intent": args.finalidade,
        "loan_int_rate": args.taxa_juros,
        "loan_percent_income": args.percentual_renda,
        "cb_person_cred_hist_length": args.historico_credito,
        "credit_score": args.pontuacao_credito,
        "previous_loan_defaults_on_file": args.inadimplencia,
    }
    linha = montar_linha(entrada)
    probabilidade = float(modelo.predict_proba(linha)[0, 1])
    limiar = float(card.get("limiar", 0.5))
    decisao = "APROVADO" if probabilidade >= limiar else "REJEITADO"
    print(f"probabilidade de aprovacao: {probabilidade:.3f}")
    print(f"limiar:                     {limiar:.2f}")
    print(f"decisao:                    {decisao}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emprestimo",
        description="Classificação de aprovação de empréstimos com Random Forest.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo_cmd = sub.add_parser("resumo", help="Números principais da base no terminal.")
    resumo_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    resumo_cmd.set_defaults(func=_comando_resumo)

    relatorio_cmd = sub.add_parser(
        "relatorio", help="Gera reports/relatorio.md, figuras e artefatos."
    )
    relatorio_cmd.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio_cmd.add_argument("--saida", default="reports/relatorio.md")
    relatorio_cmd.add_argument("--figuras", default="reports/figuras")
    relatorio_cmd.add_argument("--sem-figuras", action="store_true")
    relatorio_cmd.add_argument("--n-jobs", type=int, default=-1)
    relatorio_cmd.set_defaults(func=_comando_relatorio)

    treinar_cmd = sub.add_parser("treinar", help="Treina, avalia e salva o modelo.")
    treinar_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    treinar_cmd.add_argument("--saida", default=PASTA_PADRAO)
    treinar_cmd.add_argument("--n-jobs", type=int, default=-1)
    treinar_cmd.set_defaults(func=_comando_treinar)

    prever_cmd = sub.add_parser("prever", help="Classifica uma solicitação de empréstimo.")
    prever_cmd.add_argument("--idade", type=int, required=True)
    prever_cmd.add_argument(
        "--genero", choices=sorted(CATEGORIAS_VALIDAS["person_gender"]), required=True
    )
    prever_cmd.add_argument(
        "--escolaridade",
        choices=sorted(CATEGORIAS_VALIDAS["person_education"]),
        required=True,
    )
    prever_cmd.add_argument("--renda", type=float, required=True)
    prever_cmd.add_argument("--experiencia", type=int, required=True)
    prever_cmd.add_argument(
        "--moradia",
        choices=sorted(CATEGORIAS_VALIDAS["person_home_ownership"]),
        required=True,
    )
    prever_cmd.add_argument("--valor-emprestimo", type=float, required=True)
    prever_cmd.add_argument(
        "--finalidade",
        choices=sorted(CATEGORIAS_VALIDAS["loan_intent"]),
        required=True,
    )
    prever_cmd.add_argument("--taxa-juros", type=float, required=True)
    prever_cmd.add_argument("--percentual-renda", type=float, required=True)
    prever_cmd.add_argument("--historico-credito", type=int, required=True)
    prever_cmd.add_argument("--pontuacao-credito", type=int, required=True)
    prever_cmd.add_argument(
        "--inadimplencia",
        choices=sorted(CATEGORIAS_VALIDAS["previous_loan_defaults_on_file"]),
        required=True,
    )
    prever_cmd.add_argument("--modelo", default=PASTA_PADRAO)
    prever_cmd.set_defaults(func=_comando_prever)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
