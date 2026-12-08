import json

import pytest

from daedalus_science.core.loop import investigate
from daedalus_science.core.report import write_report
from daedalus_science.llm import LLMClient
from daedalus_science.problems import get_problem


@pytest.mark.parametrize("name", ["pendulum", "kepler"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_heuristic_rediscovers_law(tmp_path, name, seed):
    res = investigate(get_problem(name), None, seed=seed, runs_dir=tmp_path, verbose=False)
    assert res.accepted is not None
    assert res.benchmark["max"] < 0.01  # dentro de 1% da lei verdadeira em pontos novos
    assert any(a.verdict == "REFUTADA" for a in res.attempts)  # houve autorrefutação
    text = write_report(res)
    assert "ACEITA" in text and (res.run_dir / "relatorio.md").exists()
    assert (tmp_path / "daedalus.db").exists()


class FakeLLM(LLMClient):
    """Simula um modelo de linguagem: erra a dimensão, repete, e depois acerta."""
    name, model = "fake", "fake-1"

    def __init__(self):
        self.theorist_calls = 0

    def complete(self, system, user, max_tokens=1500):
        if "CRÍTICO" in system:
            return json.dumps({"critique": "Testar amplitudes máximas com fio curto.",
                               "experiments": [{"L": 0.1, "g": 25, "theta0": 1.5, "m": 1},
                                               {"L": 99, "g": 1.6, "theta0": 1.5, "m": 1}]})
        self.theorist_calls += 1
        seq = [
            '{"expression": "2*pi*sqrt(L/g) + 0*T", "rationale": "usa o alvo"}',          # símbolo do alvo
            '{"expression": "c0*sqrt(L*g)", "rationale": "teste"}',                    # dimensão errada
            '{"expression": "c0*sqrt(L/g)", "rationale": "pequenas oscilações"}',      # H1 (será refutada)
            '```json\n{"expression": "4*sqrt(L/g)*elliptic_k(sin(theta0/2)**2)", '
            '"rationale": "solução exata via integral elíptica", "prediction": "T cresce com theta0"}\n```',
        ]
        return seq[min(self.theorist_calls - 1, len(seq) - 1)]


def test_llm_path_with_validation_and_feedback(tmp_path):
    llm = FakeLLM()
    res = investigate(get_problem("pendulum"), llm, seed=0, runs_dir=tmp_path, verbose=False)
    exprs = [a.hypothesis.expression for a in res.attempts]
    assert exprs[0] == "c0*sqrt(L/g)" and res.attempts[0].verdict == "REFUTADA"
    assert res.accepted is not None and "elliptic_k" in res.accepted.hypothesis.expression
    assert res.benchmark["max"] < 0.005
    events = {e["event"] for e in res.agent_logs["theorist"]}
    assert {"llm_invalid", "llm_dimension_error"} <= events
    first = res.agent_logs["theorist"][0]
    assert first["expression"] == "2*pi*sqrt(L/g) + 0*T" and "'T'" in first["error"]
    assert "LLM" in res.attempts[0].critique or "Testar" in res.attempts[0].critique
    write_report(res)


class ForgetsTwoPi(LLMClient):
    """Reproduz o caso real do Qwen3 no Kepler: forma certa, sem a constante 2π."""
    name, model = "fake", "fake-kepler"

    def complete(self, system, user, max_tokens=1500):
        if "CRÍTICO" in system:
            return '{"critique": "ok", "experiments": []}'
        return '{"expression": "sqrt(a**3/(G*(M + m)))", "rationale": "terceira lei de Kepler com massa total"}'


def test_scale_only_error_is_diagnosed_and_fixed(tmp_path):
    res = investigate(get_problem("kepler"), ForgetsTwoPi(), seed=0, runs_dir=tmp_path, verbose=False)
    h1, h2 = res.attempts[0], res.attempts[1]
    assert h1.verdict == "REFUTADA" and h1.scale["scale_only"]
    assert "FATOR CONSTANTE" in h1.reasons[0] and "π" in h1.reasons[0]
    assert h2.hypothesis.origin == "laboratório: ajuste de escala" and h2.verdict == "ACEITA"
    assert abs(h2.fit.params["c0"] / (2 * 3.141592653589793) - 1) < 0.005
    assert res.benchmark["max"] < 0.01


class ForgetsG(LLMClient):
    """Reproduz o 2º caso real do Qwen3 no Kepler: M + m certo, mas esquece G."""
    name, model = "fake", "fake-kepler-g"

    def complete(self, system, user, max_tokens=1500):
        if "CRÍTICO" in system:
            return '{"critique": "ok", "experiments": []}'
        return '{"expression": "c0*sqrt(a**3/(M + m))", "rationale": "Kepler com massa total"}'


def test_dimension_repair_with_known_constants(tmp_path):
    res = investigate(get_problem("kepler"), ForgetsG(), seed=0, runs_dir=tmp_path, verbose=False)
    h1 = res.attempts[0]
    assert "reparo dimensional" in h1.hypothesis.origin and "G**(-1/2)" in h1.hypothesis.expression
    assert h1.verdict == "ACEITA" and abs(h1.fit.params["c0"] / (2 * 3.141592653589793) - 1) < 0.005
    assert res.agent_logs["theorist"][0]["event"] == "dimension_repaired"


def test_dimension_repair_refuses_without_constants():
    from daedalus_science.agents.heuristics import repair_dimensions
    from daedalus_science.tools import parse_hypothesis
    p = get_problem("pendulum")  # sem constantes: não pode "inventar" g
    h = parse_hypothesis("c0*sqrt(L)", p.input_names)
    assert repair_dimensions(p, h) is None


def test_bench_writes_scoreboard(tmp_path):
    from daedalus_science.bench import run_bench, summarize
    rows = run_bench(None, ["pendulum", "kepler"], [0], tmp_path, verbose=False)  # rápidos
    assert all(r["aceita"] for r in rows)
    s = summarize(rows)
    assert [x["taxa"] for x in s] == [1.0, 1.0]
    assert (tmp_path / "placar_historico.csv").exists()
    assert list(tmp_path.glob("placar_*_heuristic.md"))
