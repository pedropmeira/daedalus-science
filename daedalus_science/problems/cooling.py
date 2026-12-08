"""Resfriamento de um corpo — temperatura ao longo do tempo.

Um corpo a T0 é colocado num ambiente a Ta. A taxa de troca de calor é proporcional
à diferença de temperatura (constante de taxa r). A "natureza" integra
dT/dt = −r·(T − Ta). Mede-se a temperatura T após um tempo t.

Desafio: a lei tem estrutura ADITIVA (temperatura ambiente + parte que decai), que
não cabe num produto de potências. Introduz a dimensão de temperatura (Θ).
"""
from scipy.integrate import solve_ivp

from .base import Problem, Variable, dims


class Cooling(Problem):
    def __init__(self):
        super().__init__(
            name="cooling",
            title="Resfriamento de um corpo no ambiente",
            description=(
                "Um corpo com temperatura inicial T0 é colocado num ambiente de temperatura constante "
                "Ta. A troca de calor com o ambiente ocorre a uma taxa caracterizada pela constante r. "
                "Mede-se a temperatura T do corpo após um tempo t. Temperaturas em kelvin. "
                "Objetivo: descobrir T = f(T0, Ta, r, t)."
            ),
            inputs=[
                Variable("T0", "K", dims(Th=1), "temperatura inicial do corpo", 330.0, 420.0),
                Variable("Ta", "K", dims(Th=1), "temperatura do ambiente", 270.0, 310.0),
                Variable("r", "1/s", dims(T=-1), "constante de taxa de troca de calor", 1e-4, 1e-2, log_sample=True),
                Variable("t", "s", dims(T=1), "tempo decorrido", 0.0, 1500.0),
            ],
            target=Variable("T", "K", dims(Th=1), "temperatura do corpo no instante t"),
            noise=0.0005,
            reference_expression="Ta + (T0 - Ta)*exp(-r*t)",
            keywords=["temperatura", "resfriamento", "calor", "ambiente", "decaimento", "exponencial", "troca térmica"],
        )

    def simulate_one(self, x: dict) -> float:
        T0, Ta, r, t = x["T0"], x["Ta"], x["r"], x["t"]
        if t == 0:
            return float(T0)
        sol = solve_ivp(lambda _, T: [-r * (T[0] - Ta)], (0, t), [T0], rtol=1e-11, atol=1e-9)
        return float(sol.y[0, -1])
