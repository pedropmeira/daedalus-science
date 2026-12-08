"""Oscilador amortecido — amplitude do n-ésimo pico.

Massa m presa a uma mola k, com atrito viscoso b (força = −b·v), solta do repouso
em x0. Mede-se |x| no n-ésimo ponto de inversão (n = 1, 2, 3...). A "natureza"
integra m·x'' = −k·x − b·x' e detecta os pontos onde a velocidade se anula.

Desafio: a lei é exponencial em um grupo adimensional que combina b, m e k —
fora da família "lei de potência × série".
"""
import numpy as np
from scipy.integrate import solve_ivp

from .base import Problem, Variable, dims, DIMENSIONLESS


class Damped(Problem):
    def __init__(self):
        super().__init__(
            name="damped",
            title="Amplitude de um oscilador amortecido",
            description=(
                "Uma massa m presa a uma mola de constante k sofre atrito viscoso de coeficiente b "
                "(força de atrito proporcional à velocidade). Ela é solta do repouso com deslocamento "
                "x0 e oscila perdendo amplitude. Mede-se o deslocamento máximo A no n-ésimo ponto de "
                "inversão do movimento (n inteiro). Objetivo: descobrir A = f(x0, m, k, b, n)."
            ),
            inputs=[
                Variable("x0", "m", dims(L=1), "deslocamento inicial", 0.01, 0.5, log_sample=True),
                Variable("m", "kg", dims(M=1), "massa", 0.5, 5.0, log_sample=True),
                Variable("k", "N/m", dims(M=1, T=-2), "constante da mola", 20.0, 200.0, log_sample=True),
                Variable("b", "kg/s", dims(M=1, T=-1), "coeficiente de atrito viscoso", 0.02, 0.5, log_sample=True),
                Variable("n", "-", DIMENSIONLESS, "índice do ponto de inversão", 1, 8, integer=True),
            ],
            target=Variable("A", "m", dims(L=1), "amplitude no n-ésimo ponto de inversão"),
            noise=0.002,
            reference_expression="x0*exp(-pi*n*(b/(2*m))/sqrt(k/m - b**2/(4*m**2)))",
            keywords=["oscilador", "amortecido", "mola", "atrito", "amplitude", "decaimento", "exponencial", "oscilação"],
        )

    def simulate_one(self, x: dict) -> float:
        x0, m, k, b, n = x["x0"], x["m"], x["k"], x["b"], int(round(x["n"]))

        def rhs(t, s):
            return [s[1], (-k * s[0] - b * s[1]) / m]

        def turning(t, s):
            return s[1]

        turning.terminal = False
        turning.direction = 0
        w = np.sqrt(k / m)
        t_max = (n + 1.5) * np.pi / w * 1.2
        sol = solve_ivp(rhs, (0, t_max), [x0, 0.0], events=turning, rtol=1e-11, atol=1e-14 * x0,
                        dense_output=True, method="DOP853")
        times = [t for t in sol.t_events[0] if t > 1e-9]
        return float(abs(sol.sol(times[n - 1])[0]))
