"""Estratégias de geração de hipóteses sem modelo de linguagem.

Funcionam como linha de base (e como reserva quando o LLM falha):
1. Lei de potência guiada por análise dimensional (ajuste log-log + arredondamento
   para frações simples + constantes que fecham a dimensão).
2. Correções orientadas por resíduo: se o resíduo depende de uma variável w,
   testa termos em um grupo adimensional de w (série de potências) ou a
   substituição v → v + c·w para grandezas de mesma dimensão. O BIC escolhe.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from ..problems.base import Problem, DIMENSIONLESS, format_dims
from ..tools.dimensions import check_dimensions
from ..tools.expressions import Hypothesis, parse_hypothesis, PARAM_RE
from ..tools.fitting import fit
from ..tools.stats import bic

SIMPLE_FRACTIONS = sorted({Fraction(k, 2) for k in range(-8, 9)} | {Fraction(k, 3) for k in range(-9, 10)})


def _round_simple(x: float) -> Fraction:
    return min(SIMPLE_FRACTIONS, key=lambda f: (abs(float(f) - x), f.denominator))


def _fmt_exp(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"({f.numerator}/{f.denominator})"


def power_law(problem: Problem, X: dict, y: np.ndarray) -> Hypothesis | None:
    pos = [v for v in problem.inputs if v.low > 0]
    if not pos:
        return None
    A = np.column_stack([np.ones(len(y))] + [np.log(X[v.name]) for v in pos])
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    raw = {v.name: float(c) for v, c in zip(pos, coef[1:])}
    rounded = {k: _round_simple(v) for k, v in raw.items()}
    kept = {k: f for k, f in rounded.items() if f != 0}
    dropped = [k for k, f in rounded.items() if f == 0]

    # dimensão que falta para chegar à do alvo → tentar fechar com constantes conhecidas
    table = problem.dimension_table()
    have = [sum((f * table[k][i] for k, f in kept.items()), Fraction(0)) for i in range(3)]
    missing = [problem.target.dimension[i] - have[i] for i in range(3)]
    const_terms = {}
    note_const = ""
    if any(m != 0 for m in missing) and problem.constants:
        K = np.array([[float(c.dimension[i]) for c in problem.constants] for i in range(3)])
        sol, *_ = np.linalg.lstsq(K, np.array([float(m) for m in missing]), rcond=None)
        cand = {c.name: _round_simple(s) for c, s in zip(problem.constants, sol)}
        check = [sum((f * table[n][i] for n, f in cand.items()), Fraction(0)) for i in range(3)]
        if check == missing:
            const_terms = {n: f for n, f in cand.items() if f != 0}
            note_const = " Para fechar a dimensão do alvo foram incluídas as constantes: " + ", ".join(
                f"{n}^{f}" for n, f in const_terms.items()) + "."

    factors = [f"{k}**{_fmt_exp(f)}" for k, f in {**kept, **const_terms}.items()]
    expr = "c0*" + "*".join(factors) if factors else "c0"
    rationale = (
        "Hipótese inicial por lei de potência: regressão log-log nos dados exploratórios deu expoentes "
        + ", ".join(f"{k}≈{v:+.3f}" for k, v in raw.items())
        + "; arredondados para frações simples: " + ", ".join(f"{k}^{f}" for k, f in kept.items()) + "."
        + (f" Expoentes ≈ 0 indicam variáveis sem efeito aparente, descartadas: {', '.join(dropped)}." if dropped else "")
        + note_const
    )
    symbols = problem.input_names + [c.name for c in problem.constants]
    return parse_hypothesis(expr, symbols, rationale=rationale, origin="heurística: lei de potência")


def _dimensionless_group(problem: Problem, w: str, base_expr: sp.Expr) -> tuple[str, str] | None:
    """Devolve (expressão do grupo adimensional, descrição) para a variável w."""
    table = problem.dimension_table()
    if table[w] == DIMENSIONLESS:
        return w, f"{w} (já adimensional)"
    in_expr = {s.name for s in base_expr.free_symbols}
    same = [v.name for v in problem.inputs if v.name != w and table[v.name] == table[w]]
    same.sort(key=lambda n: n not in in_expr)
    if same:
        return f"({w}/{same[0]})", f"{w}/{same[0]} (razão entre grandezas de dimensão {format_dims(table[w])})"
    return None


def correction_candidates(problem: Problem, base: Hypothesis, flagged: list[str]) -> list[tuple[str, str]]:
    symbols = problem.input_names + [c.name for c in problem.constants]
    table = problem.dimension_table()
    k = len(base.params)
    out = []
    for w in flagged[:2]:
        g = _dimensionless_group(problem, w, base.expr)
        if g is not None:
            q, qdesc = g
            for powers in ([1], [2], [1, 2], [2, 4], [1, 2, 3], [2, 4, 6]):
                if k + len(powers) > 10:
                    continue
                terms = " + ".join(f"c{k + i}*{q}**{p}" for i, p in enumerate(powers))
                expr = f"({base.expression})*(1 + {terms})"
                out.append((expr, f"correção multiplicativa em série de {qdesc}, potências {powers}"))
        # substituição v → (v + c·w) para v de mesma dimensão presente no modelo
        if k < 10:
            for s in base.expr.free_symbols:
                if PARAM_RE.match(s.name) or s.name == w or s.name not in table:
                    continue
                if table[s.name] == table[w] and s.name in problem.input_names:
                    new = base.expr.subs(s, sp.Symbol(s.name, positive=True) + sp.Symbol(f"c{k}", real=True)
                                         * sp.Symbol(w, positive=True))
                    out.append((sp.sstr(new), f"substituição {s.name} → ({s.name} + c{k}·{w}): {w} atua somado a {s.name}"))
    seen, uniq = set(), []
    for expr, why in out:
        try:
            h = parse_hypothesis(expr, symbols)
        except Exception:
            continue
        key = sp.srepr(h.expr)
        if key not in seen:
            seen.add(key)
            uniq.append((expr, why))
    return uniq


def best_correction(problem: Problem, base: Hypothesis, flagged: list[str], X: dict, y: np.ndarray,
                    tried: set[str], rng: np.random.Generator) -> Hypothesis | None:
    symbols = problem.input_names + [c.name for c in problem.constants]
    scored = []
    for expr, why in correction_candidates(problem, base, flagged):
        h = parse_hypothesis(expr, symbols)
        if sp.srepr(h.expr) in tried:
            continue
        ok, _ = check_dimensions(h.expr, problem.dimension_table(), problem.target.dimension)
        if not ok:
            continue
        fr = fit(h, X, y, problem.constant_values(), rng, n_starts=4)
        if not fr.success:
            continue
        scored.append((bic(fr.rel_residuals, h.n_params), float(np.sqrt(np.mean(fr.rel_residuals**2))), h, why))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0])
    b, rms, h, why = scored[0]
    table = "; ".join(f"{s[2].expression} → BIC {s[0]:.1f}" for s in scored[:4])
    h.rationale = (
        f"A hipótese anterior ({base.expression}) foi refutada e o resíduo mostrou tendência sistemática em "
        f"{', '.join(flagged[:2])}. Testei {len(scored)} formas candidatas de correção nos dados exploratórios; "
        f"a de menor BIC foi a {why} (erro RMS de ajuste {rms:.3%}). Melhores candidatas: {table}."
    )
    h.origin = "heurística: correção guiada por resíduo"
    return h


def repair_dimensions(problem: Problem, h: Hypothesis) -> Hypothesis | None:
    """Tenta fechar a dimensão de uma hipótese multiplicando-a por potências das CONSTANTES conhecidas.

    Só usa constantes (ex.: G), nunca variáveis: acrescentar variável mudaria a física proposta.
    Devolve None se a soma interna já é inconsistente ou se não há potência simples que feche.
    """
    from ..tools.dimensions import DimensionError, dims_of
    if not problem.constants:
        return None
    table = problem.dimension_table()
    try:
        d = dims_of(h.expr, table)
    except DimensionError:
        return None
    missing = [problem.target.dimension[i] - d[i] for i in range(3)]
    if all(m == 0 for m in missing):
        return None
    K = np.array([[float(c.dimension[i]) for c in problem.constants] for i in range(3)])
    sol, *_ = np.linalg.lstsq(K, np.array([float(m) for m in missing]), rcond=None)
    cand = {c.name: _round_simple(x) for c, x in zip(problem.constants, sol)}
    check = [sum((f * table[n][i] for n, f in cand.items()), Fraction(0)) for i in range(3)]
    if check != missing:
        return None
    factors = "*".join(f"{n}**{_fmt_exp(f)}" for n, f in cand.items() if f != 0)
    symbols = problem.input_names + [c.name for c in problem.constants]
    fixed = parse_hypothesis(f"({h.expression})*{factors}", symbols, rationale=h.rationale, origin=h.origin)
    fixed.meta = dict(h.meta, repaired_from=h.expression, repair_factor=factors)
    return fixed
