import math

import numpy as np
import pytest

from daedalus_science.agents import Experimentalist
from daedalus_science.agents.heuristics import pi_group, power_law
from daedalus_science.core.loop import investigate
from daedalus_science.core.report import write_report
from daedalus_science.problems import get_problem
from daedalus_science.tools import check_dimensions, parse_hypothesis, predict


@pytest.mark.parametrize("name", ["damped", "cooling"])
def test_simulator_matches_reference(name):
    p = get_problem(name)
    pts = Experimentalist.latin_hypercube(p, 25, np.random.default_rng(3))
    y = np.array([p.simulate_one(q) for q in pts])
    X = {k: np.array([q[k] for q in pts]) for k in p.input_names}
    ref = parse_hypothesis(p.reference_expression, p.input_names)
    assert check_dimensions(ref.expr, p.dimension_table(), p.target.dimension)[0]
    assert np.max(np.abs(predict(ref, X, {}, {}) / y - 1)) < 1e-8


def test_integer_variable_is_rounded_by_instrument():
    p = get_problem("damped")
    assert p.clip({"x0": 0.1, "m": 1, "k": 50, "b": 0.1, "n": 3.6})["n"] == 4.0
    pts = Experimentalist.latin_hypercube(p, 20, np.random.default_rng(0))
    assert all(float(q["n"]).is_integer() for q in pts)


def test_projectile_without_drag_matches_vacuum_formula():
    p = get_problem("projectile")
    R = p.simulate_one({"v0": 20, "theta": 0.6, "m": 1, "c": 1e-12})
    assert abs(R / (20**2 * math.sin(1.2) / 9.81) - 1) < 1e-6


def test_pi_groups():
    assert pi_group(get_problem("damped"), "b")[0] in ("(b*m**(-1/2)*k**(-1/2))", "(b*k**(-1/2)*m**(-1/2))")
    assert pi_group(get_problem("cooling"), "t")[0] == "(t*r**1)"
    q = pi_group(get_problem("projectile"), "c")[0]
    h = parse_hypothesis(q, ["v0", "theta", "m", "c", "g"])
    p = get_problem("projectile")
    from daedalus_science.problems.base import DIMENSIONLESS
    assert check_dimensions(h.expr, p.dimension_table(), DIMENSIONLESS)[0]


def test_power_law_is_dimensionally_consistent_and_skips_angles():
    for name in ("pendulum", "kepler", "damped", "cooling", "projectile"):
        p = get_problem(name)
        rng = np.random.default_rng(0)
        pts = Experimentalist.latin_hypercube(p, 40, rng)
        y = p.measure(pts, rng)
        h = power_law(p, {k: np.array([q[k] for q in pts]) for k in p.input_names}, y)
        assert h is not None, name
        assert check_dimensions(h.expr, p.dimension_table(), p.target.dimension)[0], (name, h.expression)
        assert "theta" not in h.expression


@pytest.mark.parametrize("name", ["damped", "cooling"])
def test_heuristic_rediscovers_new_laws(tmp_path, name):
    res = investigate(get_problem(name), None, seed=0, runs_dir=tmp_path, verbose=False)
    assert res.accepted is not None and res.benchmark["max"] < 0.01
    assert "exp" in res.accepted.hypothesis.expression


def test_projectile_is_honestly_inconclusive(tmp_path):
    """Sem fórmula fechada: não deve 'descobrir' lei falsa; deve relatar a melhor aproximação."""
    res = investigate(get_problem("projectile"), None, seed=0, runs_dir=tmp_path, verbose=False)
    assert res.accepted is None and res.status == "inconclusiva"
    assert res.best is not None and res.best_benchmark["reference"].startswith("simulação")
    assert "Melhor aproximação" in res.conclusion
    text = write_report(res)
    assert "melhor aproximação" in text
