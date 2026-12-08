"""Linha de comando do Daedalus Science.

Exemplos:
    python -m daedalus_science list
    python -m daedalus_science run pendulum
    python -m daedalus_science run kepler --backend anthropic
    python -m daedalus_science check --backend ollama --model qwen3:8b
    python -m daedalus_science run pendulum --backend ollama --model qwen3:8b
    python -m daedalus_science run pendulum --backend openai --model gpt-x
"""
import argparse
import time
from pathlib import Path

from .core.loop import investigate
from .core.report import write_report
from .llm import LLMError, extract_json, make_client
from .problems import REGISTRY, get_problem


def main(argv=None):
    ap = argparse.ArgumentParser(prog="daedalus_science", description="Laboratório científico computacional autônomo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="lista os problemas disponíveis")
    c = sub.add_parser("check", help="testa a conexão com o modelo de linguagem")
    r = sub.add_parser("run", help="executa uma investigação autônoma")
    r.add_argument("problem", choices=sorted(REGISTRY))
    b = sub.add_parser("bench", help="placar: roda a bateria de problemas conhecidos e mede o desempenho")
    b.add_argument("--problems", nargs="+", default=None, choices=sorted(REGISTRY))
    b.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    b.add_argument("--max-iter", type=int, default=6)
    b.add_argument("--runs-dir", default="runs")
    for sp_ in (c, r, b):
        sp_.add_argument("--backend", default="ollama" if sp_ is c else "heuristic",
                         choices=["heuristic", "ollama", "anthropic", "openai"])
        sp_.add_argument("--model", default=None, help="nome do modelo (padrão: DAEDALUS_MODEL; ollama: qwen3:8b)")
        sp_.add_argument("--think", action="store_true", help="ollama: liga o modo de raciocínio (mais lento)")
        sp_.add_argument("--num-ctx", type=int, default=8192, help="ollama: tamanho do contexto em tokens")
        sp_.add_argument("--timeout", type=int, default=900, help="tempo máximo por chamada ao modelo (s)")
    r.add_argument("--max-iter", type=int, default=6)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--n-explore", type=int, default=40)
    r.add_argument("--n-test", type=int, default=20)
    r.add_argument("--arxiv", action="store_true", help="também consulta o arXiv (requer internet)")
    r.add_argument("--runs-dir", default="runs")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for name, cls in REGISTRY.items():
            print(f"{name:10s} {cls().title}")
        return

    if a.cmd == "check":
        return check_llm(a)

    if a.cmd == "bench":
        from .bench import default_problems, run_bench, summarize
        llm = make_client(a.backend, a.model, think=a.think, num_ctx=a.num_ctx, timeout=a.timeout)
        problems = a.problems or default_problems()
        label = a.backend + (f" · {llm.model}" if llm else "")
        print(f"=== Daedalus Science · placar · {label} · problemas: {', '.join(problems)} · sementes: {a.seeds} ===")
        rows = run_bench(llm, problems, a.seeds, Path(a.runs_dir), max_iter=a.max_iter)
        print("\nResumo:")
        for s in summarize(rows):
            err = f"{s['erro_max_pior']:.3%}" if s["erro_max_pior"] is not None else "—"
            print(f"  {s['problema']:10s} acertos {s['acertos']}/{s['rodadas']} · hipóteses {s['hipoteses_media']:.1f}"
                  f" · pior erro {err} · tempo médio {s['tempo_medio_s']:.0f} s · lei do LLM {s['lei_do_llm']}")
        print(f"\nPlacar salvo em {a.runs_dir}/ (placar_*.md e placar_historico.csv)")
        return

    problem = get_problem(a.problem)
    llm = make_client(a.backend, a.model, think=a.think, num_ctx=a.num_ctx, timeout=a.timeout)
    label = a.backend + (f" · {llm.model}" if llm else "") + (" · think" if getattr(llm, "think", False) else "")
    print(f"=== Daedalus Science · investigação: {problem.title} · {label} ===")
    res = investigate(problem, llm, max_iter=a.max_iter, seed=a.seed, n_explore=a.n_explore,
                      n_test=a.n_test, runs_dir=Path(a.runs_dir), use_arxiv=a.arxiv)
    write_report(res)
    print(f"\nRelatório: {res.run_dir / 'relatorio.md'}")


def check_llm(a):
    """Diagnóstico: o modelo responde? devolve JSON válido? quão rápido?"""
    if a.backend == "heuristic":
        print("O modo heuristic não usa modelo de linguagem — nada a testar.")
        return
    try:
        llm = make_client(a.backend, a.model, think=a.think, num_ctx=a.num_ctx, timeout=a.timeout)
    except LLMError as exc:
        raise SystemExit(f"[falhou] {exc}")
    print(f"Testando {a.backend} · modelo {llm.model}" + (" · think" if getattr(llm, "think", False) else "") + " ...")
    system = ("Você é um físico. Responda SOMENTE com JSON: "
              '{"expression": "<fórmula>", "rationale": "<uma frase>"}')
    user = ("Variáveis: L (comprimento, m) e g (gravidade, m/s^2). Alvo: período T (s) de um pêndulo em "
            "pequenas oscilações. Use parâmetro livre c0. Qual a fórmula?")
    t0 = time.time()
    try:
        raw = llm.complete(system, user, max_tokens=300)
        data = extract_json(raw)
    except LLMError as exc:
        raise SystemExit(f"[falhou] {exc}")
    dt = time.time() - t0
    print(f"[ok] resposta em {dt:.1f} s")
    print(f"     expressão: {data.get('expression')}")
    print(f"     justificativa: {data.get('rationale')}")
    stats = getattr(llm, "last_stats", None)
    if stats:
        print(f"     tokens: prompt {stats['tokens_prompt']} · resposta {stats['tokens_resposta']}")
    if getattr(llm, "last_thinking", ""):
        print(f"     raciocínio: {len(llm.last_thinking)} caracteres")
    print("Tudo certo para rodar: python -m daedalus_science run pendulum --backend " + a.backend
          + (f" --model {llm.model}" if a.model else "") + (" --think" if a.think else ""))


if __name__ == "__main__":
    main()
