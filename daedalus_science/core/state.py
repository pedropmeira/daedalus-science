"""Estruturas de dados compartilhadas pelo ciclo de investigação."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..tools.expressions import Hypothesis
from ..tools.fitting import FitResult


@dataclass
class Dataset:
    """Conjunto de medições de um tipo (exploração, teste ou refutação)."""
    kind: str
    points: list[dict] = field(default_factory=list)
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def extend(self, points: list[dict], y: np.ndarray):
        self.points = self.points + list(points)
        self.y = np.concatenate([self.y, np.asarray(y, float)])

    def X(self, names: list[str]) -> dict:
        return {n: np.array([p[n] for p in self.points], float) for n in names}

    def __len__(self):
        return len(self.points)


@dataclass
class Attempt:
    iteration: int
    hypothesis: Hypothesis
    dims_ok: bool
    dims_msg: str
    fit: FitResult | None = None
    metrics: dict = field(default_factory=dict)        # por conjunto: explore / test / adversarial
    correlations: list = field(default_factory=list)   # diagnóstico de resíduos
    verdict: str = "PENDENTE"                          # ACEITA | REFUTADA | REJEITADA | FALHA
    reasons: list = field(default_factory=list)
    bic: float = float("inf")
    critique: str = ""
    constants: dict = field(default_factory=dict)      # formas fechadas sugeridas p/ parâmetros
    adversarial_new: int = 0
    residuals: dict = field(default_factory=dict)      # resíduos por conjunto (para gráficos)
    scale: dict = field(default_factory=dict)          # diagnóstico: o erro é só um fator constante?

    def summary_for_agents(self) -> dict:
        return {
            "iteration": self.iteration,
            "expression": self.hypothesis.expression,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "fitted_params": {k: round(v, 6) for k, v in (self.fit.params if self.fit else {}).items()},
            "scale_diagnosis": self.scale or None,
            "metrics_rel_error": {k: {m: round(v, 5) for m, v in d.items() if m in ("rms", "max", "bias")}
                                  for k, d in self.metrics.items()},
            "residual_trends": [
                {"variable": c["variable"], "spearman_rho": round(c["rho"], 3),
                 "rho_magnitude": round(c["rho_abs"], 3), "significant": c["flagged"]}
                for c in self.correlations],
        }
