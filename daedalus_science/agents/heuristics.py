"""Estratégias de geração de hipóteses sem modelo de linguagem.

Funcionam como linha de base (e como reserva quando o LLM falha). São gerais — não
conhecem nenhum problema específico; só usam ferramentas clássicas do físico:

1. Lei de potência COM RESTRIÇÃO DIMENSIONAL: a regressão log-log só procura expoentes
   que deixam a unidade do alvo correta (variáveis e constantes); depois arredonda para
   frações simples. Ângulos (unidade rad) ficam fora: entram por funções trigonométricas.
2. Grupos adimensionais (teorema Pi de Buckingham): para cada variável suspeita, monta o
   menor produto adimensional que a contém (ex.: b/√(k·m), c·v0²/(m·g), r·t).
3. Famílias de correção sobre esses grupos, escolhidas por BIC: série de potências,
   exponencial, racional, trigonométrica, substituição v → v + c·w, e relaxação
   "equilíbrio + (inicial − equilíbrio)·f".
4. Exigência de melhora real (ΔBIC ≥ 10). Se nada melhora, para e diz isso —
   em vez de empilhar correções inúteis.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np
import sympy as sp
from scipy.linalg import null_space

from ..problems.base import DIMENSIONLESS, NDIM, Problem, format_dims
from ..tools.dimensions import check_dimensions
from ..tools.expressions import PARAM_RE, Hypothesis, parse_hypothesis
from ..tools.fitting import fit
from ..tools.stats import bic

SIMPLE_FRACTIONS = sorted({Fraction(k, 2) for k in range(-8, 9)} | {Fraction(k, 3) for k in range(-9, 10)})
MIN_BIC_GAIN = 10.0  # evidência "forte" de melhora (escala de Kass & Raftery)


def _round_simple(x: float) -> Fraction:
    return min(SIMPLE_FRACTIONS, key=lambda f: (abs(float(f) - x), f.denominator))


def _fmt_exp(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"({f.numerator}/{f.denominator})"


def _symbols(problem: Problem) -> list[str]:
    return problem.input_names + [c.name for c in problem.constants]


def _is_angle(problem: Problem, name: str) -> bool:
    try:
        return problem.var(name).unit.strip().lower() == "rad"
    except KeyError:
        return False


# --------------------------------------------------------------------- 1. lei de potência
def power_law(problem: Problem, X: dict, y: np.ndarray) -> Hypothesis | None:
    table = problem.dimension_table()
    pos = [v for v in problem.inputs if v.low > 0 and not _is_angle(problem, v.name)]
    consts = list(problem.constants)
    names = [v.name for v in pos] + [c.name for c in consts]
    if not names or np.any(y <= 0):
        return None
    D = np.array([[float(table[n][i]) for n in names] for i in range(NDIM)])
    d = np.array([float(problem.target.dimension[i]) for i in range(NDIM)])
    u_p, *_ = np.linalg.lstsq(D, d, rcond=None)
    if not np.allclose(D @ u_p, d, atol=1e-9):
        return None  # nenhuma combinação de potências tem a unidade do alvo
    N = null_space(D)
    Lin = np.column_stack([np.log(X[v.name]) for v in pos] + [np.zeros(len(y))] * len(consts))
    target = np.log(y) - Lin @ u_p
    A = np.column_stack([np.ones(len(y)), Lin @ N]) if N.size else np.ones((len(y), 1))
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    u = u_p + (N @ coef[1:] if N.size else 0)
    raw = dict(zip(names, map(float, u)))

    rounded = {n: _round_simple(v) for n, v in raw.items()}
    check = [sum((f * table[n][i] for n, f in rounded.items()), Fraction(0)) for i in range(NDIM)]
    if check != list(problem.target.dimension):
        # arredondamento quebrou a unidade: arredonda só as variáveis e fecha com constantes
        rounded = {v.name: _round_simple(raw[v.name]) for v in pos}
        fixed = _close_with_constants(problem, rounded)
        if fixed is None:
            return None
        rounded.update(fixed)
    kept = {n: f for n, f in rounded.items() if f != 0}
    dropped = [v.name for v in pos if rounded.get(v.name, 0) == 0]
    factors = [f"{n}**{_fmt_exp(f)}" for n, f in kept.items()]
    expr = "c0*" + "*".join(factors) if factors else "c0"
    angles = [v.name for v in problem.inputs if _is_angle(problem, v.name)]
    rationale = (
        "Hipótese inicial: lei de potência com a unidade do alvo garantida (regressão log-log restrita "
        "pela análise dimensional). Expoentes estimados: "
        + ", ".join(f"{n}≈{v:+.3f}" for n, v in raw.items())
        + "; arredondados para frações simples: " + (", ".join(f"{n}^{f}" for n, f in kept.items()) or "nenhum") + "."
        + (f" Sem efeito aparente (expoente ≈ 0): {', '.join(dropped)}." if dropped else "")
        + (f" Ângulos ({', '.join(angles)}) ficam de fora: entram por funções trigonométricas, não por potências."
           if angles else "")
    )
    return parse_hypothesis(expr, _symbols(problem), rationale=rationale, origin="heurística: lei de potência")


def _close_with_constants(problem: Problem, exps: dict) -> dict | None:
    table = problem.dimension_table()
    have = [sum((f * table[n][i] for n, f in exps.items()), Fraction(0)) for i in range(NDIM)]
    missing = [problem.target.dimension[i] - have[i] for i in range(NDIM)]
    if all(m == 0 for m in missing):
        return {}
    if not problem.constants:
        return None
    K = np.array([[float(c.dimension[i]) for c in problem.constants] for i in range(NDIM)])
    sol, *_ = np.linalg.lstsq(K, np.array([float(m) for m in missing]), rcond=None)
    cand = {c.name: _round_simple(x) for c, x in zip(problem.constants, sol)}
    check = [sum((f * table[n][i] for n, f in cand.items()), Fraction(0)) for i in range(NDIM)]
    return cand if check == missing else None


# --------------------------------------------------------------------- 2. grupos adimensionais
def pi_group(problem: Problem, w: str, max_partners: int = 3) -> tuple[str, str] | None:
    """Menor produto adimensional que contém w (teorema Pi), com expoentes simples."""
    table = problem.dimension_table()
    if table[w] == DIMENSIONLESS:
        return w, f"{w} (já adimensional)"
    partners = [v.name for v in problem.inputs if v.name != w and table[v.name] != DIMENSIONLESS]
    partners += [c.name for c in problem.constants]
    rhs = sp.Matrix([-table[w][i] for i in range(NDIM)])
    for size in range(1, max_partners + 1):
        for combo in combinations(partners, size):
            M = sp.Matrix([[table[n][i] for n in combo] for i in range(NDIM)])
            try:
                sol, free = M.gauss_jordan_solve(rhs)
            except ValueError:
                continue
            if free.shape[0] or any(p == 0 or abs(p) > 2 or sp.Rational(p).q > 2 for p in sol):
                continue
            parts = [w] + [f"{n}**{_fmt_exp(Fraction(int(sp.Rational(p).p), int(sp.Rational(p).q)))}"
                           for n, p in zip(combo, sol)]
            expr = "(" + "*".join(parts) + ")"
            return expr, f"{expr} (grupo adimensional de {w}, dimensão de {w}: {format_dims(table[w])})"
    return None


# --------------------------------------------------------------------- 3. famílias de correção
def correction_candidates(problem: Problem, base: Hypothesis, flagged: list[str]) -> list[tuple[str, str]]:
    table = problem.dimension_table()
    k = len(base.params)
    b = f"({base.expression})"
    out: list[tuple[str, str]] = []
    groups = []
    for w in flagged[:3]:
        g = pi_group(problem, w)
        if g is not None:
            groups.append((w, *g))

    def c(i):  # nome do i-ésimo parâmetro novo
        return f"c{k + i}"

    for w, q, qdesc in groups:
        for powers in ([1], [2], [1, 2], [2, 4], [1, 2, 3]):
            if k + len(powers) <= 10:
                terms = " + ".join(f"{c(i)}*{q}**{p}" for i, p in enumerate(powers))
                out.append((f"{b}*(1 + {terms})", f"série em {qdesc}, potências {powers}"))
        if k + 1 <= 10:
            out.append((f"{b}*exp({c(0)}*{q})", f"fator exponencial em {qdesc}"))
            out.append((f"{b}*exp({c(0)}*{q}**2)", f"fator exponencial quadrático em {qdesc}"))
            out.append((f"{b}/(1 + {c(0)}*{q})", f"fator racional 1/(1 + c·q) em {qdesc}"))
        if k + 2 <= 10:
            out.append((f"{b}*(1 + {c(0)}*{q})**{c(1)}", f"fator (1 + c·q)^p com expoente livre em {qdesc}"))
        if _is_angle(problem, w) and k + 1 <= 10:
            out.append((f"{b}*sin({c(0)}*{w})", f"fator trigonométrico sin(c·{w}) (ângulo)"))
            out.append((f"{b}*cos({c(0)}*{w})", f"fator trigonométrico cos(c·{w}) (ângulo)"))
        # substituição v → v + c·w (mesma dimensão, presente no modelo)
        if k < 10:
            for s in base.expr.free_symbols:
                if (not PARAM_RE.match(s.name) and s.name != w and s.name in problem.input_names
                        and table[s.name] == table[w]):
                    new = base.expr.subs(s, sp.Symbol(s.name, positive=True)
                                         + sp.Symbol(c(0), real=True) * sp.Symbol(w, positive=True))
                    out.append((sp.sstr(new), f"substituição {s.name} → ({s.name} + c·{w}): {w} atua somado a {s.name}"))

    # produto de dois grupos suspeitos dentro de uma exponencial (ex.: decaimento ∝ n·b/√(km))
    if k + 1 <= 10:
        for (w1, q1, _), (w2, q2, _) in combinations(groups, 2):
            out.append((f"{b}*exp({c(0)}*{q1}*{q2})", f"fator exponencial no produto dos grupos de {w1} e {w2}"))

    # relaxação: equilíbrio + (inicial − equilíbrio)·f(q), para pares com a unidade do alvo
    same = [v.name for v in problem.inputs if table[v.name] == problem.target.dimension]
    for u, v in [(u, v) for u in same for v in same if u != v]:
        for w, q, qdesc in groups:
            out.append((f"{u} + ({v} - {u})*exp(c0*{q})",
                        f"relaxação {u} + ({v} − {u})·exp(c·q), com q = {qdesc}"))

    seen, uniq = set(), []
    for expr, why in out:
        try:
            h = parse_hypothesis(expr, _symbols(problem))
        except Exception:
            continue
        key = sp.srepr(h.expr)
        if key not in seen:
            seen.add(key)
            uniq.append((expr, why))
    return uniq


def best_correction(problem: Problem, base: Hypothesis, flagged: list[str], X: dict, y: np.ndarray,
                    tried: set[str], rng: np.random.Generator, base_bic: float = float("inf")
                    ) -> tuple[Hypothesis | None, str]:
    """Devolve (hipótese, explicação). Hipótese None = nenhuma candidata melhora de verdade."""
    scored = []
    cands = correction_candidates(problem, base, flagged)
    for expr, why in cands:
        h = parse_hypothesis(expr, _symbols(problem))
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
        return None, f"nenhuma das {len(cands)} formas candidatas pôde ser ajustada"
    scored.sort(key=lambda t: t[0])
    b, rms, h, why = scored[0]
    if np.isfinite(base_bic) and b > base_bic - MIN_BIC_GAIN:
        return None, (f"testei {len(scored)} formas de correção em {', '.join(flagged[:3])}; nenhuma melhora o "
                      f"modelo de forma significativa (melhor ΔBIC = {base_bic - b:.1f} < {MIN_BIC_GAIN:.0f}). "
                      "A família de funções da heurística não parece conter a lei.")
    top = "; ".join(f"{s[2].expression} → BIC {s[0]:.1f}" for s in scored[:4])
    h.rationale = (
        f"A hipótese anterior ({base.expression}) foi refutada e o resíduo mostrou tendência em "
        f"{', '.join(flagged[:3])}. Testei {len(scored)} formas candidatas (séries, exponenciais, racionais, "
        f"trigonométricas, substituições, relaxação) sobre grupos adimensionais; a de menor BIC foi: {why} "
        f"(erro RMS de ajuste {rms:.3%}). Melhores candidatas: {top}."
    )
    h.origin = "heurística: correção guiada por resíduo"
    return h, why


# --------------------------------------------------------------------- reparo dimensional (propostas do LLM)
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
    have = {}
    missing = [problem.target.dimension[i] - d[i] for i in range(NDIM)]
    if all(m == 0 for m in missing):
        return None
    K = np.array([[float(c.dimension[i]) for c in problem.constants] for i in range(NDIM)])
    sol, *_ = np.linalg.lstsq(K, np.array([float(m) for m in missing]), rcond=None)
    cand = {c.name: _round_simple(x) for c, x in zip(problem.constants, sol)}
    check = [sum((f * table[n][i] for n, f in cand.items()), Fraction(0)) for i in range(NDIM)]
    if check != missing:
        return None
    factors = "*".join(f"{n}**{_fmt_exp(f)}" for n, f in cand.items() if f != 0)
    fixed = parse_hypothesis(f"({h.expression})*{factors}", _symbols(problem), rationale=h.rationale, origin=h.origin)
    fixed.meta = dict(h.meta, repaired_from=h.expression, repair_factor=factors)
    del have
    return fixed
