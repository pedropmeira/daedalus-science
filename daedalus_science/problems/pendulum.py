"""Pêndulo simples não linear — período em função de comprimento, gravidade e amplitude.

A "natureza" integra numericamente θ'' = -(g/L)·sin θ (sem aproximação de
pequenos ângulos). A massa é uma variável distratora: o período não depende dela.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .base import Problem, Variable, dims, DIMENSIONLESS


class Pendulum(Problem):
    def __init__(self):
        super().__init__(
            name="pendulum",
            title="Período de um pêndulo simples",
            description=(
                "Uma massa presa a um fio inextensível de comprimento L oscila num campo "
                "gravitacional uniforme g, solta do repouso com amplitude angular theta0. "
                "Mede-se o período T da oscilação. Sem atrito. Objetivo: descobrir a lei "
                "T = f(L, g, theta0, m) válida em toda a faixa de operação."
            ),
            inputs=[
                Variable("L", "m", dims(L=1), "comprimento do fio", 0.1, 3.0, log_sample=True),
                Variable("g", "m/s^2", dims(L=1, T=-2), "aceleração da gravidade", 1.6, 25.0, log_sample=True),
                Variable("theta0", "rad", DIMENSIONLESS, "amplitude angular inicial", 0.05, 1.5),
                Variable("m", "kg", dims(M=1), "massa do corpo", 0.1, 10.0, log_sample=True),
            ],
            target=Variable("T", "s", dims(T=1), "período da oscilação"),
            noise=0.002,
            reference_expression="4*sqrt(L/g)*elliptic_k(sin(theta0/2)**2)",
            keywords=["pêndulo", "oscilação", "período", "amplitude", "gravidade", "não linear", "oscilador"],
        )

    def simulate_one(self, x: dict) -> float:
        L, g, th0 = x["L"], x["g"], x["theta0"]

        def rhs(t, y):
            return [y[1], -(g / L) * np.sin(y[0])]

        def crosses_zero(t, y):  # θ passa por zero descendo → 1/4 de período
            return y[0]

        crosses_zero.terminal = True
        crosses_zero.direction = -1
        t_max = 4 * 2 * np.pi * np.sqrt(L / g)
        sol = solve_ivp(rhs, (0, t_max), [th0, 0.0], events=crosses_zero, rtol=1e-11, atol=1e-13)
        return 4.0 * float(sol.t_events[0][0])
