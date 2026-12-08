"""Projétil com resistência do ar — alcance horizontal.

Um corpo de massa m é lançado do chão com velocidade v0 e ângulo theta, sob gravidade
g e arrasto quadrático (força = c·v², oposta à velocidade). Mede-se o alcance R.

Desafio: com arrasto quadrático NÃO existe fórmula fechada para o alcance. A
referência abaixo é a própria solução numérica — o teste é ver se o sistema encontra
uma boa aproximação e declara honestamente o seu limite de validade, em vez de
"inventar" uma lei exata.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .base import Constant, Problem, Variable, dims, DIMENSIONLESS

G_EARTH = 9.81


class Projectile(Problem):
    def __init__(self):
        super().__init__(
            name="projectile",
            title="Alcance de um projétil com resistência do ar",
            description=(
                "Um corpo de massa m é lançado do chão com velocidade v0 e ângulo theta acima da "
                "horizontal, num campo gravitacional g. O ar exerce uma força de arrasto de módulo "
                "c·v² oposta à velocidade. Mede-se o alcance horizontal R (distância até voltar ao "
                "chão). Objetivo: descobrir R = f(v0, theta, m, c)."
            ),
            inputs=[
                Variable("v0", "m/s", dims(L=1, T=-1), "velocidade de lançamento", 5.0, 60.0, log_sample=True),
                Variable("theta", "rad", DIMENSIONLESS, "ângulo de lançamento", 0.15, 1.4),
                Variable("m", "kg", dims(M=1), "massa", 0.05, 5.0, log_sample=True),
                Variable("c", "kg/m", dims(M=1, L=-1), "coeficiente de arrasto", 1e-5, 1e-3, log_sample=True),
            ],
            target=Variable("R", "m", dims(L=1), "alcance horizontal"),
            constants=[Constant("g", G_EARTH, "m/s^2", dims(L=1, T=-2), "aceleração da gravidade")],
            noise=0.002,
            reference_expression="",  # sem forma fechada: avaliado contra a simulação (ver reference_numeric)
            keywords=["projétil", "lançamento", "alcance", "arrasto", "resistência do ar", "balística", "gravidade"],
        )

    reference_numeric = True

    def simulate_one(self, x: dict) -> float:
        v0, th, m, c = x["v0"], x["theta"], x["m"], x["c"]
        k = c / m

        def rhs(t, s):
            _, _, vx, vy = s
            v = np.hypot(vx, vy)
            return [vx, vy, -k * v * vx, -G_EARTH - k * v * vy]

        def ground(t, s):
            return s[1]

        ground.terminal = True
        ground.direction = -1
        t_max = 4 * v0 * np.sin(th) / G_EARTH + 1.0
        sol = solve_ivp(rhs, (0, t_max), [0.0, 0.0, v0 * np.cos(th), v0 * np.sin(th)], events=ground,
                        rtol=1e-10, atol=1e-10, method="DOP853")
        return float(sol.y_events[0][0][0])
