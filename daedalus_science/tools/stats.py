"""Métricas, diagnóstico de resíduos e reconhecimento de constantes."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import spearmanr


def error_metrics(rel_resid: np.ndarray) -> dict:
    r = np.asarray(rel_resid, float)
    if r.size == 0 or not np.all(np.isfinite(r)):
        return {"rms": float("inf"), "max": float("inf"), "bias": float("nan"), "n": int(r.size)}
    return {"rms": float(np.sqrt(np.mean(r**2))), "max": float(np.max(np.abs(r))),
            "bias": float(np.mean(r)), "n": int(r.size)}


def residual_correlations(rel_resid: np.ndarray, X: dict, alpha: float = 1e-3, min_rho: float = 0.3) -> list[dict]:
    """Detecta dependência sistemática do resíduo em cada variável (Spearman).

    Resíduo puramente ruidoso não deve se correlacionar com nenhuma variável.
    """
    out = []
    r = np.asarray(rel_resid, float)
    for name, vals in X.items():
        vals = np.asarray(vals, float)
        if np.ptp(vals) == 0 or not np.all(np.isfinite(r)):
            continue
        rho, p = spearmanr(vals, r)
        rho2, p2 = spearmanr(vals, np.abs(r - np.median(r)))  # dependência na magnitude (não monotônica)
        flagged = (abs(rho) >= min_rho and p < alpha) or (abs(rho2) >= min_rho and p2 < alpha)
        out.append({"variable": name, "rho": float(rho), "p": float(p),
                    "rho_abs": float(rho2), "p_abs": float(p2), "flagged": bool(flagged)})
    out.sort(key=lambda d: -max(abs(d["rho"]), abs(d["rho_abs"])))
    return out


def bic(rel_resid: np.ndarray, k: int) -> float:
    r = np.asarray(rel_resid, float)
    n = r.size
    rss = float(np.sum(r**2))
    if n == 0 or not math.isfinite(rss):
        return float("inf")
    return n * math.log(max(rss, 1e-300) / n) + k * math.log(n)


def _candidate_constants():
    bases = {"1": 1.0, "π": math.pi, "π²": math.pi**2, "1/π": 1 / math.pi,
             "√2": math.sqrt(2), "√3": math.sqrt(3), "√π": math.sqrt(math.pi)}
    for (bname, bval), p, q in itertools.product(bases.items(), range(1, 13), (1, 2, 3, 4, 6, 8, 12, 16, 32)):
        if math.gcd(p, q) != 1:
            continue
        frac = f"{p}" if q == 1 else f"{p}/{q}"
        if bname == "1":
            name = frac
        elif frac == "1":
            name = bname
        else:
            name = f"{frac}·{bname}" if q == 1 else f"({frac})·{bname}"
        complexity = len(str(p)) + len(str(q)) + (0 if bname == "1" else 2)
        yield name, p / q * bval, complexity


_CANDIDATES = sorted(_candidate_constants(), key=lambda t: t[2])


def recognize_constant(value: float, rel_tol: float = 2e-3) -> str | None:
    """Procura uma forma fechada simples próxima do valor ajustado (só sugestão)."""
    if not math.isfinite(value) or value == 0:
        return None
    sign = "-" if value < 0 else ""
    v = abs(value)
    for name, cand, _ in _CANDIDATES:
        if abs(cand - v) / v < rel_tol:
            return sign + name
    return None


def scale_diagnosis(rel_resid: np.ndarray, rms_tol: float) -> dict:
    """Detecta erro que é só um fator multiplicativo constante (forma certa, constante errada).

    razão = medido/previsto = 1/(1 + resíduo). Se a razão é quase a mesma em todos os
    pontos (dispersão compatível com o ruído) mas longe de 1, falta uma constante.
    """
    r = np.asarray(rel_resid, float)
    if r.size < 5 or not np.all(np.isfinite(r)) or np.any(r <= -1):
        return {}
    ratio = 1.0 / (1.0 + r)
    mean = float(np.mean(ratio))
    cv = float(np.std(ratio) / abs(mean))
    only_scale = cv <= 1.5 * rms_tol and abs(mean - 1) > 2 * rms_tol
    out = {"measured_over_predicted": round(mean, 6), "dispersion": round(cv, 6), "scale_only": bool(only_scale)}
    if only_scale:
        out["closed_form_hint"] = recognize_constant(mean)
    return out
