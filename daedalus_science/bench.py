"""Placar de validação: roda a bateria de problemas com resposta conhecida e mede o desempenho.

Uso:
    python -m daedalus_science bench                       # heurístico, todos os problemas, sementes 0 1 2
    python -m daedalus_science bench --backend ollama --model qwen3:8b --seeds 0

Gera runs/placar_<data>.md e acumula cada linha em runs/placar_historico.csv, para comparar
versões do sistema ao longo do tempo.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .core.loop import investigate
from .core.report import write_report
from .problems import REGISTRY, get_problem

FIELDS = ["data", "versao", "backend", "modelo", "problema", "semente", "aceita", "hipoteses",
          "origem_aceita", "erro_max_vs_referencia", "segundos", "rejeicoes_llm", "reparos_llm", "lei",
          "melhor_aproximacao_erro_max"]


def run_bench(llm, problems: list[str], seeds: list[int], runs_dir: Path, max_iter: int = 6,
              verbose: bool = True) -> list[dict]:
    rows = []
    backend = llm.name if llm else "heuristic"
    model = llm.model if llm else "-"
    stamp = datetime.now().isoformat(timespec="seconds")
    for name in problems:
        for seed in seeds:
            if verbose:
                print(f"[placar] {name} · semente {seed} ...", flush=True)
            t0 = time.time()
            res = investigate(get_problem(name), llm, seed=seed, max_iter=max_iter, runs_dir=runs_dir, verbose=False)
            write_report(res)
            dt = time.time() - t0
            events = res.agent_logs.get("theorist", [])
            acc = res.accepted
            row = {
                "data": stamp, "versao": __version__, "backend": backend, "modelo": model,
                "problema": name, "semente": seed,
                "aceita": bool(acc), "hipoteses": len(res.attempts),
                "origem_aceita": acc.hypothesis.origin if acc else "",
                "erro_max_vs_referencia": round(res.benchmark["max"], 6) if res.benchmark else "",
                "segundos": round(dt, 1),
                "rejeicoes_llm": sum(e["event"] in ("llm_invalid", "llm_dimension_error", "llm_duplicate") for e in events),
                "reparos_llm": sum(e["event"] == "dimension_repaired" for e in events),
                "lei": acc.hypothesis.expression if acc else (res.best.hypothesis.expression if res.best else ""),
                "melhor_aproximacao_erro_max": round(res.best_benchmark["max"], 6) if res.best_benchmark else "",
            }
            rows.append(row)
            if verbose:
                ok = "✅" if acc else "❌"
                err = (f"{row['erro_max_vs_referencia']:.3%}" if acc else
                       f"— (melhor aprox. {row['melhor_aproximacao_erro_max']:.1%})" if row["melhor_aproximacao_erro_max"] != "" else "—")
                print(f"         {ok} {row['hipoteses']} hipótese(s) · erro máx {err} · {dt:.0f} s", flush=True)
    write_outputs(rows, runs_dir)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for name in dict.fromkeys(r["problema"] for r in rows):
        rs = [r for r in rows if r["problema"] == name]
        ok = [r for r in rs if r["aceita"]]
        out.append({
            "problema": name, "rodadas": len(rs), "acertos": len(ok),
            "taxa": len(ok) / len(rs),
            "hipoteses_media": sum(r["hipoteses"] for r in rs) / len(rs),
            "erro_max_pior": max((r["erro_max_vs_referencia"] for r in ok), default=None),
            "tempo_medio_s": sum(r["segundos"] for r in rs) / len(rs),
            "lei_do_llm": sum(1 for r in ok if r["origem_aceita"].startswith("LLM")),
        })
    return out


def write_outputs(rows: list[dict], runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    hist = runs_dir / "placar_historico.csv"
    new = not hist.exists()
    with hist.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)

    r0 = rows[0]
    L = [f"# Placar de validação — {r0['data']}\n",
         f"Versão {r0['versao']} · backend **{r0['backend']}** · modelo {r0['modelo']}\n",
         "## Resumo por problema\n",
         "| Problema | Acertos | Hipóteses (média) | Pior erro vs. lei real | Tempo médio | Lei aceita veio do LLM |",
         "|---|---|---|---|---|---|"]
    for s in summarize(rows):
        err = f"{s['erro_max_pior']:.3%}" if s["erro_max_pior"] is not None else "—"
        L.append(f"| {s['problema']} | {s['acertos']}/{s['rodadas']} ({s['taxa']:.0%}) | {s['hipoteses_media']:.1f} | "
                 f"{err} | {s['tempo_medio_s']:.0f} s | {s['lei_do_llm']} |")
    L += ["", "## Rodadas\n",
          "| Problema | Semente | Resultado | Hipóteses | Origem da lei | Erro máx | Tempo | Rejeições LLM | Reparos |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        err = (f"{r['erro_max_vs_referencia']:.3%}" if r["aceita"] else
               f"— (melhor aprox. {r['melhor_aproximacao_erro_max']:.1%})" if r["melhor_aproximacao_erro_max"] != "" else "—")
        L.append(f"| {r['problema']} | {r['semente']} | {'✅' if r['aceita'] else '❌'} | {r['hipoteses']} | "
                 f"{r['origem_aceita'] or '—'} | {err} | {r['segundos']:.0f} s | {r['rejeicoes_llm']} | {r['reparos_llm']} |")
    path = runs_dir / f"placar_{datetime.now():%Y%m%d-%H%M%S}_{r0['backend']}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def default_problems() -> list[str]:
    return list(REGISTRY)
