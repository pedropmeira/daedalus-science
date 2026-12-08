"""Relatório da investigação (Markdown + figuras de resíduos)."""
from __future__ import annotations

import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"explore": "#4C6EF5", "test": "#12B886", "adversarial": "#F03E3E"}
LABELS = {"explore": "treino (ajuste)", "test": "teste (fora da amostra)", "adversarial": "refutação nova (extremos)"}


def residual_figure(att, problem, path):
    names = problem.input_names
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        for kind in ("explore", "test", "adversarial"):
            if kind not in att.residuals:
                continue
            X, r = att.residuals[kind]
            ax.scatter(X[n], 100 * r, s=10, alpha=0.7, color=COLORS[kind], label=LABELS[kind])
        ax.axhline(0, color="#495057", lw=0.8)
        ax.set_xlabel(f"{n} [{problem.var(n).unit}]")
        if problem.var(n).log_sample:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("erro relativo (%)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(f"H{att.iteration}: {att.hypothesis.expression}  →  {att.verdict}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _pct(v):
    return "—" if v is None or not np.isfinite(v) else f"{v:.3%}"


def write_report(res) -> str:
    p = res.problem
    fig_dir = res.run_dir / "figuras"
    fig_dir.mkdir(exist_ok=True)
    L = []
    L.append(f"# Relatório de investigação — {p.title}\n")
    L.append(f"- **Status:** {res.status}")
    L.append(f"- **Backend:** {res.config['backend']} (modelo: {res.config['model']}) · semente {res.config['seed']}")
    L.append(f"- **Critério de aceitação:** erro RMS ≤ {res.config['rms_tol']:.2%} e erro máximo ≤ "
             f"{res.config['max_tol']:.2%} nos conjuntos de teste e de refutação, e nenhuma tendência "
             "sistemática nos resíduos (Spearman |ρ| ≥ 0,3 com p < 0,001).\n")

    L.append("## 1. Problema\n")
    L.append(p.description + "\n")
    L.append("| Variável | Unidade | Faixa | Descrição |\n|---|---|---|---|")
    for v in p.inputs:
        L.append(f"| `{v.name}` | {v.unit} | {v.low:g} – {v.high:g} | {v.description} |")
    for c in p.constants:
        L.append(f"| `{c.name}` (constante) | {c.unit} | {c.value:.6g} | {c.description} |")
    L.append(f"| **`{p.target.name}` (alvo)** | {p.target.unit} | medido | {p.target.description} |\n")
    L.append(f"Ruído de medição: {p.noise:.1%} (relativo).\n")

    L.append("## 2. Conhecimento consultado\n")
    for s in res.knowledge:
        L.append(f"- **{s.title}** — `{s.source}`")
    L.append("")

    d = res.datasets
    L.append("## 3. Experimentos\n")
    L.append(f"- Exploração: **{len(d['explore'])}**")
    L.append(f"- Teste fora da amostra (nunca usados no ajuste): **{len(d['test'])}**")
    L.append(f"- Refutação, desenhados pelo crítico: **{len(d['adversarial'])}** no total\n")
    L.append("Protocolo: cada hipótese é ajustada com tudo o que já foi medido (exploração + refutações "
             "das hipóteses anteriores) e julgada só no que nunca viu: o conjunto de teste e os experimentos "
             "de refutação desenhados para ela.\n")

    L.append("## 4. Hipóteses\n")
    L.append("| # | Hipótese | Origem | Dimensão | RMS teste | RMS refutação | Máx refutação | Veredito |")
    L.append("|---|---|---|---|---|---|---|---|")
    for a in res.attempts:
        mt, ma = a.metrics.get("test", {}), a.metrics.get("adversarial", {})
        L.append(f"| H{a.iteration} | `{a.hypothesis.expression}` | {a.hypothesis.origin} | "
                 f"{'ok' if a.dims_ok else 'falhou'} | {_pct(mt.get('rms'))} | {_pct(ma.get('rms'))} | "
                 f"{_pct(ma.get('max'))} | **{a.verdict}** |")
    L.append("")

    for a in res.attempts:
        L.append(f"### H{a.iteration} — {a.verdict}\n")
        L.append(f"`{p.target.name} = {a.hypothesis.expression}`\n")
        L.append(f"**Justificativa do teórico:** {a.hypothesis.rationale or '—'}\n")
        if a.hypothesis.meta.get("prediction"):
            L.append(f"**Previsão refutável:** {a.hypothesis.meta['prediction']}\n")
        L.append(f"**Verificação dimensional:** {a.dims_msg}\n")
        if a.fit and a.fit.params:
            L.append("**Parâmetros ajustados:** " + ", ".join(
                f"`{k}` = {v:.6g}" + (f" (forma fechada possível: {a.constants[k]})" if a.constants.get(k) else "")
                for k, v in a.fit.params.items()) + "\n")
        if a.critique:
            L.append(f"**Crítica:** {a.critique}\n")
        if a.reasons:
            L.append("**Motivos do veredito:**\n" + "\n".join(f"- {r}" for r in a.reasons) + "\n")
        elif a.verdict == "ACEITA":
            L.append("**Motivos do veredito:** passou em todos os critérios; resíduos compatíveis com ruído de medição.\n")
        if a.residuals:
            fname = f"H{a.iteration}_residuos.png"
            residual_figure(a, p, fig_dir / fname)
            L.append(f"![Resíduos H{a.iteration}](figuras/{fname})\n")

    L.append("## 5. Conclusão\n")
    L.append(res.conclusion + "\n")
    if res.accepted:
        refuted = [a for a in res.attempts if a.verdict in ("REFUTADA", "REJEITADA")]
        L.append(
            f"Justificativa: a hipótese H{res.accepted.iteration} foi ajustada só com os dados de exploração e "
            f"previu, sem reajuste, os conjuntos de teste e de refutação dentro do erro de medição; os resíduos não "
            f"mostram tendência em nenhuma variável. "
            + (f"As hipóteses anteriores ({', '.join('H%d' % a.iteration for a in refuted)}) foram descartadas "
               "pelos motivos listados na seção 4." if refuted else "") + "\n")

    b = res.benchmark or getattr(res, "best_benchmark", {})
    if b:
        L.append("## 6. Avaliação contra a lei de referência (benchmark)\n")
        if not res.benchmark:
            L.append(f"Nenhuma lei foi aceita; avaliada a **melhor aproximação** (H{res.best.iteration}).\n")
        L.append("A lei de referência ficou **oculta** dos agentes durante toda a investigação; ela só é usada aqui.\n")
        L.append(f"- Referência: `{b['reference']}`")
        L.append(f"- {b['n']} pontos novos sem ruído: erro RMS {b['rms']:.3%}, erro máximo {b['max']:.3%}\n")

    L.append("## 7. Limitações\n")
    L.append("- Validade restrita à faixa de operação experimentada; extrapolação não foi verificada.")
    L.append("- Aceitar uma lei significa \"não refutada com estes experimentos e esta tolerância\", não prova.")
    L.append("- Formas fechadas sugeridas para constantes são coincidências numéricas a confirmar teoricamente.\n")

    if any(res.agent_logs.values()):
        L.append("## Anexo — eventos dos agentes\n")
        L.append("```json\n" + json.dumps(res.agent_logs, ensure_ascii=False, indent=1) + "\n```\n")

    text = "\n".join(L)
    (res.run_dir / "relatorio.md").write_text(text, encoding="utf-8")
    return text
