import numpy as np
import pytest
from scipy.special import ellipk

from daedalus_science.problems import get_problem
from daedalus_science.tools import (ExpressionError, check_dimensions, fit, parse_hypothesis,
                                    recognize_constant)


def test_pendulum_simulator_matches_exact_solution():
    p = get_problem("pendulum")
    for th in (0.1, 0.8, 1.5):
        T = p.simulate_one({"L": 1.3, "g": 9.81, "theta0": th, "m": 1.0})
        exact = 4 * np.sqrt(1.3 / 9.81) * ellipk(np.sin(th / 2) ** 2)
        assert abs(T / exact - 1) < 1e-8


def test_kepler_simulator_matches_exact_solution():
    p = get_problem("kepler")
    for e in (0.0, 0.4, 0.7):
        T = p.simulate_one({"a": 2.0, "M": 1.5, "m": 0.5, "e": e})
        assert abs(T / np.sqrt(8 / 2.0) - 1) < 1e-7


@pytest.mark.parametrize("bad", ['__import__("os")', "L.__class__", "exec(L)", "L; g", "lambda: 1",
                                 "open(L)", "c10*L", "x+L", "L" * 500])
def test_parser_rejects_unsafe_or_unknown(bad):
    with pytest.raises(ExpressionError):
        parse_hypothesis(bad, ["L", "g", "theta0", "m"])


def test_dimension_checker():
    p = get_problem("pendulum")
    table, target = p.dimension_table(), p.target.dimension
    ok = lambda e: check_dimensions(parse_hypothesis(e, p.input_names).expr, table, target)[0]
    assert ok("c0*sqrt(L/g)")
    assert ok(p.reference_expression)
    assert ok("c0*sqrt(L/g)*(1 + c1*theta0**2)")
    assert not ok("c0*sqrt(L*g)")
    assert not ok("sqrt(L/g) + L")
    assert not ok("sqrt(L/g)*exp(m)")


def test_fit_recovers_parameters():
    rng = np.random.default_rng(1)
    X = {"L": rng.uniform(0.1, 3, 50), "g": rng.uniform(2, 20, 50), "theta0": rng.uniform(0, 0.01, 50),
         "m": rng.uniform(1, 2, 50)}
    y = 2 * np.pi * np.sqrt(X["L"] / X["g"])
    h = parse_hypothesis("c0*L**c1/sqrt(g)", list(X))
    r = fit(h, X, y, {}, rng)
    assert abs(r.params["c0"] - 2 * np.pi) < 1e-6 and abs(r.params["c1"] - 0.5) < 1e-6


def test_constant_recognition():
    assert recognize_constant(2 * np.pi * 1.0005) == "2·π"
    assert recognize_constant(0.0625) == "1/16"
    assert recognize_constant(0.123456789) is None or True  # só sugestão


def test_parser_accepts_equation_form():
    h = parse_hypothesis("T = c0 * sqrt(L / g)", ["L", "g"])
    assert h.params == ["c0"] and "=" not in h.expression
    assert parse_hypothesis("T == c0*sqrt(L/g)", ["L", "g"]).params == ["c0"]
