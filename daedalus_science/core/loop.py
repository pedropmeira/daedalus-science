"""Ciclo de investigação autônoma.

Problema → conhecimento → exploração → [hipótese → verificação dimensional →
ajuste → previsão fora da amostra → experimentos de refutação → veredito] → ...
→ conclusão justificada + avaliação contra a lei de referência oculta.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..agents import Critic, Experimentalist, Theorist
from ..knowledge import Snippet, search_arxiv, search_notes
from ..llm import LLMClient
from ..problems.base import Problem
from ..tools.dimensions import check_dimensions
from ..tools.expressions import parse_hypothesis
from ..tools.fitting import fit, predict
from ..tools.stats import bic, error_metrics, recognize_constant, residual_correlations, scale_diagnosis
from .state import Attempt, Dataset
from .store import Store


@dataclass
class InvestigationResult:
    problem: Problem
    attempts: list[Attempt]
    accepted: Attempt | None
    knowledge: list[Snippet]
    datasets: dict
    benchmark: dict
    run_dir: Path
    status: str
    conclusion: str
    config: dict = field(default_factory=dict)
    agent_logs: dict = field(default_factory=dict)


def investigate(problem: Problem, llm: LLMClient | None = None, *, max_iter: int = 6, seed: int = 0,
                n_explore: int = 40, n_test: int = 20, runs_dir: Path = Path("runs"),
                use_arxiv: bool = False, verbose: bool = True) -> InvestigationResult:
    rng = np.random.default_rng(seed)
    backend = llm.name if llm else "heuristic"
    model = llm.model if llm else "-"
    run_dir = Path(runs_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{problem.name}_{backend}_s{seed}"
    store = Store(Path(runs_dir) / "daedalus.db", run_dir)
    store.start(problem.name, backend, model, seed)
    say = print if verbose else (lambda *a, **k: None)
    names = problem.input_names
    consts = problem.constant_values()

    experimentalist, theorist, critic = Experimentalist(), Theorist(llm), Critic(llm)

    # 1) Conhecimento relacionado
    query = " ".join([problem.title, problem.description, *problem.keywords])
    knowledge = search_notes(query)
    if use_arxiv:
        knowledge += search_arxiv(" ".join(problem.keywords[:3]))
    store.event("knowledge", sources=[s.source for s in knowledge])
    say(f"[conhecimento] {len(knowledge)} fontes: {', '.join(s.title for s in knowledge)}")

    # 2) Exploração e conjunto de teste (fora da amostra)
    explore, test, adversarial = Dataset("explore"), Dataset("test"), Dataset("adversarial")
    pts = experimentalist.design_exploration(problem, n_explore, rng)
    explore.extend(pts, problem.measure(pts, rng)); store.experiments("explore", explore.points, explore.y)
    pts = experimentalist.design_test(problem, n_test, rng)
    test.extend(pts, problem.measure(pts, rng)); store.experiments("test", test.points, test.y)
    say(f"[experimentos] exploração: {len(explore)} | teste: {len(test)}")

    attempts: list[Attempt] = []
    accepted = None
    for it in range(1, max_iter + 1):
        h = theorist.propose(problem, explore, attempts, knowledge, rng)
        if h is None:
            say("[teórico] sem novas hipóteses a propor")
            break
        ok, msg = check_dimensions(h.expr, problem.dimension_table(), problem.target.dimension)
        att = Attempt(iteration=it, hypothesis=h, dims_ok=ok, dims_msg=msg)
        say(f"\n[H{it}] {h.expression}   ({h.origin})")
        if not ok:
            att.verdict, att.reasons = "REJEITADA", [f"inconsistência dimensional: {msg}"]
            store.hypothesis(att); attempts.append(att)
            say(f"   → REJEITADA: {msg}")
            continue

        # ajuste apenas nos dados de exploração
        att.fit = fit(h, explore.X(names), explore.y, consts, rng)
        if not att.fit.success:
            att.verdict, att.reasons = "FALHA", [f"ajuste falhou: {att.fit.message}"]
            store.hypothesis(att); attempts.append(att)
            say("   → FALHA no ajuste")
            continue
        att.bic = bic(att.fit.rel_residuals, h.n_params)
        att.constants = {p: recognize_constant(v) for p, v in att.fit.params.items()}

        # o crítico desenha experimentos para tentar refutar (somados aos desafios anteriores)
        pts, att.critique = critic.design_refutation(problem, h, att.fit.params, rng)
        y_new = problem.measure(pts, rng)
        hid = store.hypothesis(att)  # registro preliminar para ligar os experimentos
        store.experiments("adversarial", pts, y_new, hypothesis_id=hid)
        adversarial.extend(pts, y_new)
        att.adversarial_new = len(pts)

        # previsões (sem reajuste) e diagnóstico
        all_r, all_X = [], {n: [] for n in names}
        for ds in (explore, test, adversarial):
            X = ds.X(names)
            r = predict(h, X, consts, att.fit.params) / ds.y - 1.0
            att.metrics[ds.kind] = error_metrics(r)
            att.residuals[ds.kind] = (X, r)
            all_r.append(r)
            for n in names:
                all_X[n].append(X[n])
        att.scale = scale_diagnosis(np.concatenate(all_r), critic.rms_tol)
        att.correlations = residual_correlations(np.concatenate(all_r), {n: np.concatenate(v) for n, v in all_X.items()})
        critic.judge(att)
        store.conn.execute("UPDATE hypotheses SET metrics_json=?, verdict=?, reasons_json=?, bic=? WHERE id=?",
                           (json.dumps(att.metrics), att.verdict,
                            json.dumps(att.reasons, ensure_ascii=False), att.bic, hid))
        store.conn.commit()
        store.event("verdict", iteration=it, verdict=att.verdict, reasons=att.reasons, metrics=att.metrics)
        attempts.append(att)

        params = ", ".join(f"{k}={v:.5g}" + (f" (≈{att.constants[k]})" if att.constants.get(k) else "")
                           for k, v in att.fit.params.items())
        say(f"   parâmetros: {params or '-'}")
        say(f"   erro RMS — teste: {att.metrics['test']['rms']:.3%} | refutação: {att.metrics['adversarial']['rms']:.3%}"
            f" | máx refutação: {att.metrics['adversarial']['max']:.3%}")
        say(f"   → {att.verdict}" + (": " + "; ".join(att.reasons) if att.reasons else ""))
        if att.verdict == "ACEITA":
            accepted = att
            break

    # 3) Conclusão
    if accepted:
        status = "concluída"
        conclusion = (f"Lei aceita: {problem.target.name} = {accepted.hypothesis.expression} com "
                      + ", ".join(f"{k}={v:.6g}" for k, v in accepted.fit.params.items())
                      + f". Sobreviveu a {len(adversarial)} experimentos de refutação e {len(test)} de teste.")
    else:
        status = "inconclusiva"
        conclusion = f"Nenhuma hipótese sobreviveu à refutação em {len(attempts)} tentativas."
    say(f"\n[conclusão] {conclusion}")

    # 4) Avaliação contra a lei de referência (oculta durante a investigação)
    benchmark = evaluate_against_reference(problem, accepted, rng) if problem.reference_expression else {}
    if benchmark:
        say(f"[benchmark] erro máx. contra a lei de referência em {benchmark['n']} pontos novos: "
            f"{benchmark['max']:.3%} (RMS {benchmark['rms']:.3%})")
    store.finish(status, conclusion)

    return InvestigationResult(problem, attempts, accepted, knowledge,
                               {"explore": explore, "test": test, "adversarial": adversarial},
                               benchmark, run_dir, status, conclusion,
                               config={"backend": backend, "model": model, "seed": seed, "max_iter": max_iter,
                                       "n_explore": n_explore, "n_test": n_test,
                                       "rms_tol": critic.rms_tol, "max_tol": critic.max_tol},
                               agent_logs={"theorist": theorist.log, "critic": critic.log})


def evaluate_against_reference(problem: Problem, accepted: Attempt | None, rng, n: int = 400) -> dict:
    if accepted is None:
        return {}
    pts = Experimentalist.latin_hypercube(problem, n, rng)
    X = {k: np.array([p[k] for p in pts]) for k in problem.input_names}
    ref = parse_hypothesis(problem.reference_expression, problem.input_names + [c.name for c in problem.constants])
    y_ref = predict(ref, X, problem.constant_values(), {})
    y_hat = predict(accepted.hypothesis, X, problem.constant_values(), accepted.fit.params)
    m = error_metrics(y_hat / y_ref - 1)
    m["reference"] = problem.reference_expression
    return m
