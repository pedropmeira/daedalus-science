from .base import Problem, Variable, Constant, dims, DIMENSIONLESS, NDIM, format_dims
from .pendulum import Pendulum
from .kepler import Kepler
from .damped import Damped
from .cooling import Cooling
from .projectile import Projectile

REGISTRY = {
    "pendulum": Pendulum,
    "kepler": Kepler,
    "damped": Damped,
    "cooling": Cooling,
    "projectile": Projectile,
}


def get_problem(name: str) -> Problem:
    try:
        return REGISTRY[name]()
    except KeyError:
        raise SystemExit(f"Problema desconhecido: {name}. Disponíveis: {', '.join(REGISTRY)}")
