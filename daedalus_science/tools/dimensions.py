"""Verificador de consistência dimensional (M, L, T).

Primeiro portão de validação: uma hipótese dimensionalmente inconsistente é
rejeitada antes de qualquer experimento.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..problems.base import DIMENSIONLESS, format_dims
from .expressions import PARAM_RE


class DimensionError(ValueError):
    pass


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _scale(a, k):
    return tuple(x * k for x in a)


def _to_fraction(num) -> Fraction:
    if isinstance(num, sp.Rational):
        return Fraction(int(num.p), int(num.q))
    return Fraction(float(num)).limit_denominator(1000)


def dims_of(expr: sp.Expr, table: dict) -> tuple:
    if expr.is_Symbol:
        if PARAM_RE.match(expr.name):
            return DIMENSIONLESS  # parâmetros livres são adimensionais
        if expr.name not in table:
            raise DimensionError(f"símbolo sem dimensão conhecida: {expr.name}")
        return table[expr.name]
    if expr.is_Number or isinstance(expr, sp.NumberSymbol):
        return DIMENSIONLESS
    if expr.is_Add:
        ds = [dims_of(a, table) for a in expr.args]
        if any(d != ds[0] for d in ds):
            terms = ", ".join(f"[{a}] → {format_dims(d)}" for a, d in zip(expr.args, ds))
            raise DimensionError(f"soma de grandezas com dimensões diferentes: {terms}")
        return ds[0]
    if expr.is_Mul:
        out = DIMENSIONLESS
        for a in expr.args:
            out = _add(out, dims_of(a, table))
        return out
    if expr.is_Pow:
        base, exp = expr.args
        db = dims_of(base, table)
        if exp.is_number:
            return _scale(db, _to_fraction(exp))
        de = dims_of(exp, table)
        if db != DIMENSIONLESS or de != DIMENSIONLESS:
            raise DimensionError(f"expoente simbólico exige base e expoente adimensionais: {expr}")
        return DIMENSIONLESS
    if isinstance(expr, sp.Abs):
        return dims_of(expr.args[0], table)
    if isinstance(expr, sp.Function):
        for a in expr.args:
            d = dims_of(a, table)
            if d != DIMENSIONLESS:
                raise DimensionError(
                    f"argumento de {expr.func.__name__} deve ser adimensional, mas tem {format_dims(d)}")
        return DIMENSIONLESS
    raise DimensionError(f"construção não suportada: {expr}")


def check_dimensions(expr: sp.Expr, table: dict, target_dims: tuple) -> tuple[bool, str]:
    try:
        d = dims_of(expr, table)
    except DimensionError as exc:
        return False, str(exc)
    if d != target_dims:
        return False, f"dimensão obtida {format_dims(d)} ≠ dimensão do alvo {format_dims(target_dims)}"
    return True, "consistente"
