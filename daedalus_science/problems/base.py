"""Definição de problemas científicos para o laboratório virtual.

Um Problem é uma "bancada experimental": tem variáveis de entrada controláveis
(com faixa de operação do instrumento), uma grandeza medida (alvo), constantes
físicas conhecidas e um simulador que faz o papel da natureza.

Regra de honestidade: a lei de referência (`reference_expression`) fica oculta
dos agentes. Ela só é usada no final, para avaliar a investigação (benchmark).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

BASE_DIMS = ("M", "L", "T", "Θ")  # massa, comprimento, tempo, temperatura
NDIM = len(BASE_DIMS)


def dims(M=0, L=0, T=0, Th=0) -> tuple:
    return (Fraction(M), Fraction(L), Fraction(T), Fraction(Th))


DIMENSIONLESS = dims()


@dataclass
class Variable:
    name: str
    unit: str
    dimension: tuple
    description: str
    low: float = 0.0
    high: float = 0.0
    log_sample: bool = False  # amostrar em escala log (faixas de várias ordens de grandeza)
    integer: bool = False     # variável discreta (ex.: número de ciclos): o instrumento só aceita inteiros

    def public(self) -> dict:
        return {
            "name": self.name,
            "unit": self.unit,
            "dimension": format_dims(self.dimension),
            "description": self.description,
            "range": [self.low, self.high],
            **({"integer": True} if self.integer else {}),
        }


@dataclass
class Constant:
    name: str
    value: float
    unit: str
    dimension: tuple
    description: str

    def public(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "dimension": format_dims(self.dimension),
            "description": self.description,
        }


@dataclass
class Problem:
    name: str
    title: str
    description: str
    inputs: list[Variable]
    target: Variable
    constants: list[Constant] = field(default_factory=list)
    noise: float = 0.002  # ruído relativo de medição (desvio-padrão)
    reference_expression: str = ""  # OCULTA dos agentes
    keywords: list[str] = field(default_factory=list)

    # ---- interface pública (o que os agentes podem ver) ----
    def public_spec(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputs": [v.public() for v in self.inputs],
            "target": self.target.public(),
            "constants": [c.public() for c in self.constants],
            "measurement_noise_rel": self.noise,
        }

    @property
    def input_names(self) -> list[str]:
        return [v.name for v in self.inputs]

    def var(self, name: str) -> Variable:
        for v in self.inputs:
            if v.name == name:
                return v
        raise KeyError(name)

    def dimension_table(self) -> dict:
        table = {v.name: v.dimension for v in self.inputs}
        table.update({c.name: c.dimension for c in self.constants})
        return table

    def constant_values(self) -> dict:
        return {c.name: c.value for c in self.constants}

    # ---- laboratório ----
    def simulate_one(self, x: dict) -> float:  # pragma: no cover - abstrato
        raise NotImplementedError

    def clip(self, x: dict) -> dict:
        """Os instrumentos só operam dentro da faixa: pontos fora são trazidos para o limite."""
        out = {}
        for v in self.inputs:
            val = float(x.get(v.name, (v.low + v.high) / 2))
            val = min(max(val, v.low), v.high)
            out[v.name] = float(round(val)) if v.integer else val
        return out

    def measure(self, points: list[dict], rng: np.random.Generator) -> np.ndarray:
        """Executa os experimentos e devolve a medição com ruído relativo."""
        y = np.array([self.simulate_one(self.clip(p)) for p in points], dtype=float)
        return y * (1.0 + self.noise * rng.standard_normal(len(y)))


def format_dims(d) -> str:
    parts = [f"{b}^{e}" if e != 1 else b for b, e in zip(BASE_DIMS, d) if e != 0]
    return " ".join(parts) if parts else "adimensional"
