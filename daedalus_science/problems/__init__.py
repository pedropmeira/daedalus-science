from .base import Problem, Variable, Constant, dims, DIMENSIONLESS, format_dims
from .pendulum import Pendulum
from .kepler import Kepler

REGISTRY = {
    "pendulum": Pendulum,
    "kepler": Kepler,
}


def get_problem(name: str) -> Problem:
    try:
        return REGISTRY[name]()
    except KeyError:
        raise SystemExit(f"Problema desconhecido: {name}. Disponíveis: {', '.join(REGISTRY)}")
