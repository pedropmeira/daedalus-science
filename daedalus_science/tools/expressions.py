"""Parser seguro de expressões matemáticas propostas pelos agentes.

Nenhum texto vindo de um modelo de linguagem é executado como código. A
expressão passa por uma lista branca de tokens (variáveis do problema,
constantes, parâmetros livres c0..c9, funções permitidas, números e
operadores) antes de virar um objeto SymPy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import scipy.special
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

ALLOWED_FUNCTIONS = {
    "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "elliptic_k": sp.elliptic_k, "Abs": sp.Abs,
}
ALLOWED_CONSTANTS = {"pi": sp.pi}
PARAM_RE = re.compile(r"^c\d$")
TOKEN_RE = re.compile(r"\s+|\*\*|[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[+\-*/(),^]")

# funções numéricas usadas na avaliação (lambdify)
NUMERIC_MODULES = [{"elliptic_k": scipy.special.ellipk}, "scipy", "numpy"]


class ExpressionError(ValueError):
    pass


@dataclass
class Hypothesis:
    expression: str
    expr: sp.Expr
    params: list[str]
    rationale: str = ""
    origin: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_params(self) -> int:
        return len(self.params)


def parse_hypothesis(text: str, allowed_symbols: list[str], rationale: str = "", origin: str = "") -> Hypothesis:
    text = (text or "").strip()
    if "=" in text:  # tolera "T = ..." ou "T == ..." (fica só o lado direito)
        text = text.split("=")[-1].strip()
    text = text.replace("^", "**")
    if not text:
        raise ExpressionError("expressão vazia")
    if len(text) > 400:
        raise ExpressionError("expressão longa demais (máx. 400 caracteres)")

    tokens = TOKEN_RE.findall(text)
    if "".join(tokens) != text:
        raise ExpressionError("a expressão contém caracteres não permitidos")

    allowed = set(allowed_symbols)
    local: dict = {}
    for tok in tokens:
        if not re.match(r"[A-Za-z_]", tok):
            continue
        if tok in allowed:
            local[tok] = sp.Symbol(tok, positive=True) if tok not in local else local[tok]
        elif PARAM_RE.match(tok):
            local[tok] = sp.Symbol(tok, real=True)
        elif tok in ALLOWED_FUNCTIONS:
            local[tok] = ALLOWED_FUNCTIONS[tok]
        elif tok in ALLOWED_CONSTANTS:
            local[tok] = ALLOWED_CONSTANTS[tok]
        else:
            raise ExpressionError(f"símbolo não permitido: '{tok}'")

    safe_globals = {"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "Symbol": sp.Symbol}
    try:
        expr = parse_expr(text, local_dict=local, global_dict=safe_globals,
                          transformations=standard_transformations, evaluate=True)
    except Exception as exc:  # erro de sintaxe
        raise ExpressionError(f"erro de sintaxe: {exc}") from exc

    if not isinstance(expr, sp.Expr):
        raise ExpressionError("o resultado não é uma expressão matemática")

    params = sorted({s.name for s in expr.free_symbols if PARAM_RE.match(s.name)})
    return Hypothesis(expression=text, expr=expr, params=params, rationale=rationale, origin=origin)


def symbols_in(h: Hypothesis) -> list[str]:
    return sorted(s.name for s in h.expr.free_symbols if not PARAM_RE.match(s.name))
