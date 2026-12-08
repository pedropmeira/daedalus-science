"""Problema de dois corpos — período orbital.

A "natureza" integra a órbita relativa de dois corpos sob gravitação newtoniana.
Unidades astronômicas: UA, ano, massa solar (G = 4π² UA³ M☉⁻¹ ano⁻²).
A excentricidade é uma variável distratora: o período não depende dela.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .base import Problem, Variable, Constant, dims, DIMENSIONLESS

G_ASTRO = 4 * np.pi**2


class Kepler(Problem):
    def __init__(self):
        super().__init__(
            name="kepler",
            title="Período orbital de um sistema de dois corpos",
            description=(
                "Dois corpos de massas M (principal) e m (companheiro) orbitam um ao outro "
                "sob gravitação newtoniana. A órbita relativa tem semieixo maior a e "
                "excentricidade e. Mede-se o período orbital T. Objetivo: descobrir a lei "
                "T = f(a, M, m, e) válida em toda a faixa de operação."
            ),
            inputs=[
                Variable("a", "UA", dims(L=1), "semieixo maior da órbita relativa", 0.3, 30.0, log_sample=True),
                Variable("M", "M_sol", dims(M=1), "massa do corpo principal", 1.0, 10.0, log_sample=True),
                Variable("m", "M_sol", dims(M=1), "massa do corpo companheiro", 0.01, 1.0, log_sample=True),
                Variable("e", "-", DIMENSIONLESS, "excentricidade da órbita", 0.0, 0.7),
            ],
            target=Variable("T", "ano", dims(T=1), "período orbital"),
            constants=[
                Constant("G", G_ASTRO, "UA^3/(M_sol·ano^2)", dims(L=3, M=-1, T=-2), "constante gravitacional"),
            ],
            noise=0.002,
            reference_expression="2*pi*sqrt(a**3/(G*(M+m)))",
            keywords=["órbita", "gravitação", "período", "dois corpos", "massa", "planeta", "kepler"],
        )

    def simulate_one(self, x: dict) -> float:
        a, M, m, e = x["a"], x["M"], x["m"], x["e"]
        mu = G_ASTRO * (M + m)
        r_apo = a * (1 + e)
        v_apo = np.sqrt(mu * (1 - e) / (a * (1 + e)))

        def rhs(t, s):
            px, py, vx, vy = s
            r3 = (px * px + py * py) ** 1.5
            return [vx, vy, -mu * px / r3, -mu * py / r3]

        def periapsis(t, s):  # y cruza zero descendo → meio período
            return s[1]

        periapsis.terminal = True
        periapsis.direction = -1
        t_max = 4 * 2 * np.pi * np.sqrt(a**3 / mu)
        sol = solve_ivp(rhs, (0, t_max), [r_apo, 0.0, 0.0, v_apo], events=periapsis,
                        rtol=1e-11, atol=1e-13, method="DOP853")
        return 2.0 * float(sol.t_events[0][0])
