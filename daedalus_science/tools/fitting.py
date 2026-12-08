"""Ajuste de parâmetros livres e avaliação de hipóteses contra dados."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

from .expressions import Hypothesis, NUMERIC_MODULES, PARAM_RE


@dataclass
class FitResult:
    params: dict
    rel_residuals: np.ndarray
    success: bool
    message: str = ""


def _compile(h: Hypothesis, input_names: list[str], const_names: list[str]):
    data_syms = [sp.Symbol(n, positive=True) for n in input_names + const_names]
    # garante que os símbolos da expressão coincidam (mesmas suposições)
    rename = {s: sp.Symbol(s.name, positive=True) for s in h.expr.free_symbols if not PARAM_RE.match(s.name)}
    expr = h.expr.xreplace(rename)
    param_syms = [sp.Symbol(p, real=True) for p in h.params]
    expr = expr.xreplace({s: sp.Symbol(s.name, real=True) for s in expr.free_symbols if PARAM_RE.match(s.name)})
    return sp.lambdify(data_syms + param_syms, expr, modules=NUMERIC_MODULES)


def predict(h: Hypothesis, X: dict, constants: dict, params: dict) -> np.ndarray:
    input_names = list(X.keys())
    const_names = list(constants.keys())
    f = _compile(h, input_names, const_names)
    n = len(next(iter(X.values())))
    args = [np.asarray(X[k], float) for k in input_names] + [np.full(n, constants[c]) for c in const_names]
    args += [params[p] for p in h.params]
    with np.errstate(all="ignore"):
        out = f(*args)
    out = np.broadcast_to(np.asarray(out, dtype=complex), (n,))
    real = np.where(np.abs(out.imag) < 1e-12 * (1 + np.abs(out.real)), out.real, np.nan)
    return real.astype(float)


def fit(h: Hypothesis, X: dict, y: np.ndarray, constants: dict, rng: np.random.Generator,
        n_starts: int = 8) -> FitResult:
    """Ajusta os parâmetros minimizando o erro relativo (pred/medido − 1)."""
    input_names = list(X.keys())
    const_names = list(constants.keys())
    try:
        f = _compile(h, input_names, const_names)
    except Exception as exc:
        return FitResult({}, np.full(len(y), np.nan), False, f"falha ao compilar: {exc}")
    n = len(y)
    base_args = [np.asarray(X[k], float) for k in input_names] + [np.full(n, constants[c]) for c in const_names]

    def resid(theta):
        with np.errstate(all="ignore"):
            pred = f(*base_args, *theta)
        pred = np.broadcast_to(np.asarray(pred, dtype=complex), (n,))
        r = pred.real / y - 1.0
        bad = ~np.isfinite(r) | (np.abs(pred.imag) > 1e-9)
        r = np.where(bad, 1e3, r)
        return r

    if not h.params:
        r = resid([])
        ok = bool(np.all(np.abs(r) < 1e3))
        return FitResult({}, r, ok, "sem parâmetros livres")

    k = len(h.params)
    starts = [np.ones(k), np.zeros(k) + 0.1]
    starts += [rng.lognormal(0, 1.5, k) * rng.choice([-1, 1], k) for _ in range(n_starts)]
    best = None
    for x0 in starts:
        try:
            with warnings.catch_warnings():  # exponenciais podem estourar durante a busca: são descartadas
                warnings.simplefilter("ignore", RuntimeWarning)
                res = least_squares(resid, x0, method="lm", max_nfev=4000)
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return FitResult({}, np.full(n, np.nan), False, "ajuste falhou")
    r = resid(best.x)
    params = {p: float(v) for p, v in zip(h.params, best.x)}
    return FitResult(params, r, bool(np.all(np.abs(r) < 1e3)), "ok")
