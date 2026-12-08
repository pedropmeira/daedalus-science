import json

import pytest

import daedalus_science.llm as llm_mod
from daedalus_science.__main__ import main
from daedalus_science.core.loop import investigate
from daedalus_science.llm import LLMError, OllamaClient, extract_json, strip_reasoning
from daedalus_science.problems import get_problem


def test_strip_reasoning_with_braces_inside_think():
    raw = '<think>Talvez {"expression": "errada"} ... ou {L/g}?</think>\n{"expression": "c0*sqrt(L/g)"}'
    assert extract_json(raw)["expression"] == "c0*sqrt(L/g)"
    assert strip_reasoning("</think> {\"a\": 1}") == '{"a": 1}'
    assert strip_reasoning('{"a": 1} <think> cortado') == '{"a": 1}'


def _fake_post(responses, calls):
    def post(url, payload, headers, timeout=120):
        calls.append({"url": url, "payload": payload, "timeout": timeout})
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    return post


def _ollama_reply(content, thinking="", reason="stop"):
    return {"message": {"role": "assistant", "content": content, "thinking": thinking},
            "done_reason": reason, "prompt_eval_count": 100, "eval_count": 20, "total_duration": 2_000_000_000}


def test_ollama_payload_and_response(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post([_ollama_reply('{"x": 1}', thinking="hmm")], calls))
    c = OllamaClient("qwen3:8b", think=True, num_ctx=8192)
    assert c.complete("sys", "user", max_tokens=1000) == '{"x": 1}'
    p = calls[0]["payload"]
    assert calls[0]["url"].endswith("/api/chat")
    assert p["think"] is True and p["format"] == "json" and p["stream"] is False
    assert p["options"]["num_ctx"] == 8192 and p["options"]["num_predict"] == 7000
    assert c.last_thinking == "hmm" and c.last_stats["segundos"] == 2.0


def test_ollama_think_off_by_default_and_retry_without_think(monkeypatch):
    calls = []
    responses = [LLMError('HTTP 400 em x: {"error":"model does not support thinking"}'), _ollama_reply("{}")]
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post(responses, calls))
    c = OllamaClient("modelo-sem-think")
    c.complete("s", "u")
    assert calls[0]["payload"]["think"] is False
    assert "think" not in calls[1]["payload"]


def test_ollama_helpful_errors(monkeypatch):
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post([LLMError("falha de conexão com x: refused")], []))
    with pytest.raises(LLMError, match="ollama serve"):
        OllamaClient().complete("s", "u")
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post([LLMError('HTTP 404: model "qwen3:8b" not found')], []))
    with pytest.raises(LLMError, match="ollama pull qwen3:8b"):
        OllamaClient().complete("s", "u")
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post([_ollama_reply("{", reason="length")], []))
    with pytest.raises(LLMError, match="cortada"):
        OllamaClient().complete("s", "u")


def test_full_investigation_through_ollama_client(monkeypatch, tmp_path):
    """Investigação inteira passando pelo cliente Ollama (servidor simulado com respostas tipo Qwen3)."""
    theorist = iter([
        '{"expression": "c0*sqrt(L/g)", "rationale": "pequenas oscilações"}',
        '{"expression": "c0*sqrt(L/g)*(1 + c1*theta0**2 + c2*theta0**4)", '
        '"rationale": "período cresce com a amplitude; série par", "prediction": "c1 perto de 1/16"}',
    ])

    def post(url, payload, headers, timeout=120):
        system = payload["messages"][0]["content"]
        if "CRÍTICO" in system:
            content = json.dumps({"critique": "amplitude máxima", "experiments": [
                {"L": 0.1, "g": 25, "theta0": 1.5, "m": 0.1}]})
        else:
            content = next(theorist)
        return _ollama_reply(content, thinking="<raciocínio>")

    monkeypatch.setattr(llm_mod, "_post_json", post)
    res = investigate(get_problem("pendulum"), OllamaClient("qwen3:8b"), seed=0, runs_dir=tmp_path, verbose=False)
    assert [a.verdict for a in res.attempts] == ["REFUTADA", "ACEITA"]
    assert res.attempts[1].hypothesis.origin == "LLM (qwen3:8b)"
    assert res.benchmark["max"] < 0.01


def test_check_command(monkeypatch, capsys):
    monkeypatch.setattr(llm_mod, "_post_json", _fake_post(
        [_ollama_reply('{"expression": "c0*sqrt(L/g)", "rationale": "pêndulo"}')], []))
    main(["check", "--backend", "ollama"])
    out = capsys.readouterr().out
    assert "[ok]" in out and "c0*sqrt(L/g)" in out
