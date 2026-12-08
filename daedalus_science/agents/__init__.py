"""Agentes do laboratório: Teórico, Experimentalista e Crítico.

Princípio central: o modelo de linguagem PROPÕE (hipóteses, experimentos,
críticas); os verificadores DECIDEM (dimensão, ajuste, previsão fora da
amostra, tendência de resíduos). Nenhum veredito depende da opinião do LLM.
"""
from __future__ import annotations

import json

import numpy as np
import sympy as sp

from ..core.state import Attempt, Dataset
from ..knowledge import Snippet
from ..llm import LLMClient, LLMError, extract_json
from ..problems.base import Problem
from ..tools.dimensions import check_dimensions
from ..tools.expressions import ALLOWED_FUNCTIONS, ExpressionError, Hypothesis, parse_hypothesis
from . import heuristics
from .prompts import CRITIC_SYSTEM, THEORIST_SYSTEM


# ---------------------------------------------------------------- Experimentalista
class Experimentalist:
    """Planeja experimentos de exploração e de teste (amostragem por hipercubo latino)."""

    @staticmethod
    def latin_hypercube(problem: Problem, n: int, rng: np.random.Generator) -> list[dict]:
        cols = {}
        for v in problem.inputs:
            u = (rng.permutation(n) + rng.random(n)) / n
            if v.log_sample and v.low > 0:
                cols[v.name] = np.exp(np.log(v.low) + u * (np.log(v.high) - np.log(v.low)))
            else:
                cols[v.name] = v.low + u * (v.high - v.low)
        return [problem.clip({k: float(cols[k][i]) for k in cols}) for i in range(n)]

    def design_exploration(self, problem, n, rng):
        return self.latin_hypercube(problem, n, rng)

    def design_test(self, problem, n, rng):
        return self.latin_hypercube(problem, n, rng)


def _worst_rms(a: Attempt) -> float:
    vals = [a.metrics.get(k, {}).get("rms", float("inf")) for k in ("test", "adversarial")]
    return max(vals)


# ---------------------------------------------------------------- Teórico
class Theorist:
    def __init__(self, llm: LLMClient | None = None, max_retries: int = 3):
        self.llm = llm
        self.max_retries = max_retries
        self.log: list[dict] = []

    def propose(self, problem: Problem, explore: Dataset, history: list[Attempt], knowledge: list[Snippet],
                rng: np.random.Generator) -> Hypothesis | None:
        tried = {sp.srepr(a.hypothesis.expr) for a in history}
        h = self._scale_fix(problem, history, tried)
        if h is not None:
            return h
        if self.llm is not None:
            h = self._propose_llm(problem, explore, history, knowledge, tried)
            if h is not None:
                return h
        return self._propose_heuristic(problem, explore, history, tried, rng)

    # -- ajuste de escala automático
    def _scale_fix(self, problem, history, tried):
        """Se a última hipótese errou só por um fator constante, testa-a com uma constante livre."""
        if not history:
            return None
        last = history[-1]
        if last.verdict != "REFUTADA" or not last.scale.get("scale_only"):
            return None
        k = len(last.hypothesis.params)
        if k >= 10:
            return None
        symbols = problem.input_names + [c.name for c in problem.constants]
        h = parse_hypothesis(f"c{k}*({last.hypothesis.expression})", symbols)
        if sp.srepr(h.expr) in tried:
            return None
        hint = last.scale.get("closed_form_hint")
        h.rationale = (f"Passo automático do laboratório: H{last.iteration} errou por um fator constante "
                       f"(medido/previsto ≈ {last.scale['measured_over_predicted']:.6g}"
                       + (f" ≈ {hint}" if hint else "") + ") sem tendência nos resíduos. Mantive a forma "
                       f"funcional e acrescentei a constante livre c{k}.")
        h.origin = "laboratório: ajuste de escala"
        return h

    # -- heurístico
    def _propose_heuristic(self, problem, explore, history, tried, rng):
        X, y = explore.X(problem.input_names), explore.y
        if not any(a.hypothesis.origin.startswith("heurística") for a in history):
            h = heuristics.power_law(problem, X, y)  # linha de base própria antes de corrigir hipóteses alheias
            if h is not None and sp.srepr(h.expr) not in tried:
                return h
        refuted = [a for a in history if a.verdict == "REFUTADA"]
        if not refuted:
            return None
        base = min(refuted, key=_worst_rms)  # melhor hipótese = menor erro no PIOR conjunto (teste ou extremos)
        flagged = [c["variable"] for c in base.correlations if c["flagged"]]
        if not flagged:  # erro alto sem tendência clara: tenta as variáveis de maior correlação
            flagged = [c["variable"] for c in base.correlations[:2]]
        h, why = heuristics.best_correction(problem, base.hypothesis, flagged, X, y, tried, rng, base_bic=base.bic)
        if h is None:
            self.log.append({"event": "heuristic_no_progress", "base": base.hypothesis.expression, "detail": why})
        return h

    # -- LLM
    def _propose_llm(self, problem, explore, history, knowledge, tried):
        symbols = problem.input_names + [c.name for c in problem.constants]
        system = THEORIST_SYSTEM.format(functions=", ".join(sorted(ALLOWED_FUNCTIONS)), target=problem.target.name)
        allowed = ", ".join(symbols) + ", c0..c9, pi, " + ", ".join(sorted(ALLOWED_FUNCTIONS))
        rows = [dict(p, **{problem.target.name: round(float(t), 6)}) for p, t in zip(explore.points[:20], explore.y[:20])]
        rows = [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
        user = (
            f"## Problema\n{json.dumps(problem.public_spec(), ensure_ascii=False, indent=1)}\n\n"
            f"## Conhecimento relacionado\n" + "\n\n".join(f"### {s.title} ({s.source})\n{s.text}" for s in knowledge)
            + f"\n\n## Amostra dos dados exploratórios ({len(explore)} medições no total)\n"
            + json.dumps(rows, ensure_ascii=False)
            + "\n\n## Hipóteses já testadas\n"
            + (json.dumps([a.summary_for_agents() for a in history], ensure_ascii=False, indent=1) if history else "nenhuma")
            + "\n\nProponha a próxima hipótese."
        )
        feedback = ""
        for attempt in range(self.max_retries):
            expr_txt = ""
            try:
                raw = self.llm.complete(system, user + feedback)
                data = extract_json(raw)
                expr_txt = str(data.get("expression", ""))
                h = parse_hypothesis(expr_txt, symbols,
                                     rationale=str(data.get("rationale", "")), origin=f"LLM ({self.llm.model})")
                h.meta["prediction"] = str(data.get("prediction", ""))
            except (LLMError, ExpressionError) as exc:
                self.log.append({"event": "llm_invalid", "error": str(exc), "expression": expr_txt})
                feedback = (f"\n\nSua resposta anterior foi rejeitada"
                            + (f" (expressão: {expr_txt!r})" if expr_txt else "") + f": {exc}. "
                            f"Símbolos permitidos: {allowed}. Escreva só o lado direito, sem "
                            f"'{problem.target.name}' e sem '='. Responda só com o JSON.")
                continue
            if sp.srepr(h.expr) in tried:
                self.log.append({"event": "llm_duplicate", "expression": h.expression})
                feedback = f"\n\nA expressão {h.expression} já foi testada. Proponha outra."
                continue
            ok, msg = check_dimensions(h.expr, problem.dimension_table(), problem.target.dimension)
            if not ok:
                fixed = heuristics.repair_dimensions(problem, h)
                if fixed is not None and sp.srepr(fixed.expr) not in tried:
                    self.log.append({"event": "dimension_repaired", "expression": h.expression,
                                     "factor": fixed.meta["repair_factor"], "error": msg})
                    fixed.origin = f"LLM ({self.llm.model}) + reparo dimensional"
                    fixed.rationale = (h.rationale + f" [Reparo do laboratório: a expressão proposta "
                                       f"({h.expression}) tinha {msg}; multiplicada por "
                                       f"{fixed.meta['repair_factor']} para fechar a dimensão do alvo.]")
                    return fixed
                self.log.append({"event": "llm_dimension_error", "expression": h.expression, "error": msg})
                feedback = f"\n\nA expressão {h.expression} é dimensionalmente inconsistente: {msg}. Corrija."
                continue
            return h
        self.log.append({"event": "llm_fallback_heuristic"})
        return None


# ---------------------------------------------------------------- Crítico
class Critic:
    def __init__(self, llm: LLMClient | None = None, rms_tol: float = 0.005, max_tol: float = 0.012):
        self.llm = llm
        self.rms_tol = rms_tol
        self.max_tol = max_tol
        self.log: list[dict] = []

    def design_refutation(self, problem: Problem, h: Hypothesis, fitted: dict, rng: np.random.Generator,
                          per_var: int = 3) -> tuple[list[dict], str]:
        """Experimentos nos cantos e extremos da faixa — onde aproximações costumam quebrar."""
        names = problem.input_names
        pts = []
        # cantos do hipercubo (até 32)
        for mask in range(min(2 ** len(names), 32)):
            pts.append({v.name: (v.high if (mask >> i) & 1 else v.low) for i, v in enumerate(problem.inputs)})
        # cada variável no extremo, demais aleatórias
        base = Experimentalist.latin_hypercube(problem, per_var * 2 * len(names), rng)
        j = 0
        for v in problem.inputs:
            for edge in (v.low, v.high):
                for _ in range(per_var):
                    p = dict(base[j]); p[v.name] = edge; pts.append(p); j += 1
        critique = (f"Crítico (sistemático): {len(pts)} experimentos nos cantos e extremos da faixa de operação, "
                    "onde aproximações costumam falhar.")
        if self.llm is not None:
            extra, text = self._llm_points(problem, h, fitted)
            pts += extra
            if text:
                critique = text + f" [+{len(extra)} experimentos propostos pelo LLM; {len(pts) - len(extra)} sistemáticos]"
        return [problem.clip(p) for p in pts], critique

    def _llm_points(self, problem, h, fitted):
        user = (f"## Problema\n{json.dumps(problem.public_spec(), ensure_ascii=False, indent=1)}\n\n"
                f"## Hipótese a refutar\n{h.expression}\nParâmetros ajustados: {json.dumps(fitted)}\n"
                f"Justificativa do teórico: {h.rationale}\n\nProponha os experimentos.")
        try:
            data = extract_json(self.llm.complete(CRITIC_SYSTEM, user, max_tokens=1200))
            pts = []
            for p in data.get("experiments", [])[:8]:
                if isinstance(p, dict) and all(n in p for n in problem.input_names):
                    pts.append({n: float(p[n]) for n in problem.input_names})
            return pts, str(data.get("critique", ""))
        except (LLMError, ValueError, TypeError) as exc:
            self.log.append({"event": "critic_llm_error", "error": str(exc)})
            return [], ""

    def judge(self, att: Attempt) -> None:
        """Veredito determinístico a partir das evidências (o LLM não interfere)."""
        reasons = []
        for split in ("test", "adversarial"):
            m = att.metrics.get(split)
            if not m:
                continue
            label = "teste (fora da amostra)" if split == "test" else "refutação (extremos)"
            if not np.isfinite(m["rms"]):
                reasons.append(f"previsões inválidas (NaN/inf) no conjunto de {label}")
                continue
            if m["rms"] > self.rms_tol:
                reasons.append(f"erro RMS {m['rms']:.2%} no conjunto de {label} > tolerância {self.rms_tol:.2%}")
            if m["max"] > self.max_tol:
                reasons.append(f"erro máximo {m['max']:.2%} no conjunto de {label} > tolerância {self.max_tol:.2%}")
        for c in att.correlations:
            if c["flagged"]:
                rho = c["rho"] if abs(c["rho"]) >= abs(c["rho_abs"]) else c["rho_abs"]
                reasons.append(f"resíduo com tendência sistemática em {c['variable']} (Spearman ρ={rho:+.2f})")
        if reasons and att.scale.get("scale_only"):
            hint = att.scale.get("closed_form_hint")
            reasons.insert(0, (
                f"o erro é só um FATOR CONSTANTE: medido/previsto ≈ {att.scale['measured_over_predicted']:.6g}"
                + (f" (≈ {hint})" if hint else "")
                + f" em todos os pontos (dispersão {att.scale['dispersion']:.2%}). A forma funcional parece "
                "correta; falta apenas uma constante multiplicativa"))
        att.reasons = reasons
        att.verdict = "REFUTADA" if reasons else "ACEITA"
