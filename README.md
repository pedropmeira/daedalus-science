# Daedalus Science — v0.3

Laboratório científico computacional autônomo da DAEDALUS. A v0 é um **primeiro
pesquisador artificial que investiga de verdade**: recebe um problema, consulta
conhecimento, faz experimentos, formula hipóteses, tenta refutá-las e registra
conclusões justificadas.

> Princípio central: **o modelo de linguagem propõe; os verificadores decidem.**
> Nenhum veredito depende da opinião de um LLM. Toda hipótese passa por checagem
> dimensional, ajuste, previsão fora da amostra e experimentos de refutação.

## Resultado atual — placar heurístico (sem LLM), 3 sementes por problema

| Problema | O que desafia | Acertos | Lei encontrada | Erro máx. vs. lei real |
|---|---|---|---|---|
| Pêndulo não linear | correção em série da amplitude | 3/3 | `c0·√(L/g)·(1 + c1·θ0² + c2·θ0⁴)`, c0 ≈ 2π, c1 ≈ 1/16 | 0,06% |
| Dois corpos (Kepler) | massa total M + m | 3/3 | `c0·a^(3/2)/√(G·(M + c1·m))`, c0 ≈ 2π, c1 ≈ 1 | 0,03% |
| Oscilador amortecido | exponencial num grupo adimensional | 3/3 | `x0·exp(c1·n·b/√(k·m))`, c1 ≈ −π/2 | 0,13% |
| Resfriamento | estrutura aditiva + temperatura (Θ) | 3/3 | `Ta + (T0 − Ta)·exp(c0·r·t)`, c0 ≈ −1 | 0,01% |
| Projétil com arrasto | **não tem fórmula fechada** | 0/3 (esperado) | conclui "inconclusivo" e relata a melhor aproximação | — |

O projétil é o controle de honestidade: o sistema não deve "descobrir" uma lei que não existe.
Variáveis distratoras (massa do pêndulo, excentricidade da órbita) são descartadas sozinhas, e a
lei de referência fica **oculta** dos agentes. Relatórios de exemplo em [`exemplos/`](exemplos/).

Com **Qwen3 8b local** (Ollama, notebook com GPU de 4 GB), na v0.2: pêndulo resolvido na 1ª
hipótese em 3 min; Kepler em 2 hipóteses em 8 min.

## Como cumpre os 7 critérios de sucesso

| Critério | Onde acontece |
|---|---|
| 1. Receber ou identificar um problema | `problems/` — bancada com variáveis, faixas, constantes e simulador |
| 2. Pesquisar conhecimentos relacionados | `knowledge/` — notas locais + arXiv opcional (`--arxiv`) |
| 3. Formular uma hipótese própria | `agents.Theorist` — LLM ou heurística (lei de potência + análise dimensional) |
| 4. Desenvolver um modelo matemático | expressão SymPy com parâmetros livres `c0..c9`, ajustados aos dados |
| 5. Executar um experimento computacional | `agents.Experimentalist` + simulador (integração numérica de EDOs) |
| 6. Tentar refutar a própria hipótese | `agents.Critic` — experimentos nos extremos + veredito determinístico |
| 7. Registrar resultados e justificar | `core/store.py` (SQLite + JSONL) e `core/report.py` (relatório + gráficos) |

## Ciclo de investigação

```
Problema → Conhecimento → Exploração (40 medições) + Teste (20, nunca usadas no ajuste)
  └─► Teórico propõe hipótese
        → portão 1: consistência dimensional (rejeita antes de gastar experimento)
        → ajuste dos parâmetros só nos dados de exploração
        → Crítico desenha experimentos de refutação (cantos/extremos + LLM)
        → previsão SEM reajuste em teste e refutação
        → diagnóstico de resíduos (tendência por variável, Spearman)
        → veredito: ACEITA | REFUTADA | REJEITADA
  └─► se refutada: motivos e tendências voltam ao Teórico → nova hipótese
→ Conclusão justificada + avaliação contra a lei de referência oculta
```

**Protocolo de dados:** cada hipótese é ajustada com tudo o que já foi medido (exploração +
refutações das hipóteses anteriores) e julgada só no que nunca viu: o conjunto de teste e os
experimentos de refutação desenhados especificamente para ela.

**Critério de aceitação:** erro RMS ≤ 0,5% e máximo ≤ 1,2% em teste e refutação
(ruído de medição: 0,2%), e nenhuma tendência sistemática nos resíduos.

## Estrutura

```
daedalus_science/
├── __main__.py            # linha de comando (list, check, run, bench)
├── bench.py               # placar de validação
├── problems/              # bancadas: pendulum, kepler, damped, cooling, projectile (base.py: interface)
├── tools/
│   ├── expressions.py     # parser seguro (lista branca de tokens — nada é executado)
│   ├── dimensions.py      # verificador dimensional M, L, T
│   ├── fitting.py         # ajuste de parâmetros (erro relativo, múltiplos chutes)
│   └── stats.py           # métricas, resíduos, BIC, reconhecimento de constantes
├── agents/                # Teórico, Experimentalista, Crítico + heurísticas + prompts
├── llm/                   # clientes Ollama, Anthropic e compatível com OpenAI (só urllib)
├── knowledge/             # notas locais + busca no arXiv
└── core/                  # loop.py (ciclo), store.py (registro), report.py (relatório)
tests/                     # 41 testes (simuladores, segurança, dimensão, heurística, ponta a ponta, LLM/Ollama simulados, placar)
exemplos/                  # relatórios gerados pela v0
```

## Uso rápido no Windows (scripts .bat)

Dê um duplo clique; cada script grava um log `*_log.txt` na pasta.

| Script | O que faz |
|---|---|
| `instalar.bat` | Cria o `.venv`, instala as dependências e roda os testes |
| `testar_qwen.bat` | Confere o Ollama, baixa o `qwen3:8b` se faltar e testa a conexão |
| `rodar_qwen.bat` / `rodar_qwen_kepler.bat` | Uma investigação com o Qwen3 (pêndulo / Kepler) |
| `placar_heuristico.bat` | Placar completo no modo heurístico (segundos) |
| `placar_qwen.bat` | Placar completo com o Qwen3 (pode levar 1–2 h com 5 problemas) |
| `salvar_versao.bat` | Roda os testes e, se tudo passar, faz commit e envia ao GitHub |

## Placar de validação

```bash
python -m daedalus_science bench                                   # heurístico, sementes 0 1 2
python -m daedalus_science bench --backend ollama --model qwen3:8b --seeds 0 1
```

Roda todos os problemas com resposta conhecida e mede: taxa de acerto, número de hipóteses,
pior erro contra a lei real, tempo, rejeições e reparos das propostas do LLM. Gera
`runs/placar_<data>.md` e acumula tudo em `runs/placar_historico.csv` (com a versão do sistema),
para saber se cada mudança melhorou ou piorou o desempenho.

## Instalação

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                  # deve passar 41 testes
```

## Uso

```bash
python -m daedalus_science list
python -m daedalus_science run pendulum                      # modo heurístico (sem LLM)
python -m daedalus_science run kepler --seed 3 --max-iter 8
```

### Com Qwen3 local (Ollama) — recomendado, sem custo

1. Instale o Ollama (ollama.com) e baixe o modelo:
   ```bash
   ollama pull qwen3:8b
   ```
2. Teste a conexão antes de rodar uma investigação inteira:
   ```bash
   python -m daedalus_science check --model qwen3:8b
   ```
   Deve aparecer `[ok]`, a fórmula proposta e o tempo de resposta.
3. Rode a investigação:
   ```bash
   python -m daedalus_science run pendulum --backend ollama --model qwen3:8b
   python -m daedalus_science run pendulum --backend ollama --model qwen3:8b --think   # raciocínio ligado
   ```

| Opção | O que faz |
|---|---|
| `--think` | Liga o modo de raciocínio do Qwen3. Hipóteses melhores, porém bem mais lento. Desligado por padrão. |
| `--num-ctx 8192` | Tamanho do contexto. O padrão do Ollama é curto e cortaria o prompt sem avisar. |
| `--timeout 900` | Tempo máximo por chamada, em segundos. |

**Qual tamanho usar num notebook com GPU de 4 GB e 16 GB de RAM:**

| Modelo | Comportamento esperado |
|---|---|
| `qwen3:4b` | Cabe inteiro na GPU → mais rápido. Bom para testar o fluxo. |
| `qwen3:8b` | Não cabe inteiro na GPU, divide com a CPU → mais lento, hipóteses melhores. **Ponto de partida.** |
| `qwen3:14b` | Roda quase todo na CPU → muito lento. |
| `qwen3:30b-a3b` | Não cabe em 16 GB de RAM. |

O backend usa a API nativa do Ollama (`/api/chat`), com saída JSON forçada e controle do raciocínio.
Blocos `<think>` são descartados antes de ler a resposta.

### Com Claude (API Anthropic)
```bash
set ANTHROPIC_API_KEY=sk-ant-...          # PowerShell: $env:ANTHROPIC_API_KEY="..."
python -m daedalus_science run pendulum --backend anthropic
```
A API é cobrada à parte da assinatura do Claude (créditos no Claude Console).

### Com qualquer API compatível com OpenAI
```bash
set OPENAI_BASE_URL=https://.../v1
set OPENAI_API_KEY=...
python -m daedalus_science run pendulum --backend openai --model <nome>
```

Cada execução gera `runs/<data>_<problema>_<backend>_s<semente>/` com `relatorio.md`,
`figuras/` e `log.jsonl`; o histórico de todas as investigações fica em `runs/daedalus.db`.

> Se o LLM responder algo inválido (JSON quebrado, símbolo não permitido, dimensão
> errada, hipótese repetida), o erro volta para ele como feedback (até 3 tentativas);
> se ainda falhar, o Teórico usa a heurística e registra o evento no relatório.

## Como adicionar um problema

1. Crie `problems/meu_problema.py` herdando de `Problem`: variáveis com unidade,
   dimensão (M, L, T) e faixa; alvo; constantes; `simulate_one(x)`; e,
   se houver, `reference_expression` (oculta, só para avaliação).
2. Registre em `problems/__init__.py` → `REGISTRY`.
3. Adicione notas gerais em `knowledge/notes/` (métodos, não a resposta).

## Mecanismos de correção do laboratório

Surgiram de falhas reais observadas com o Qwen3 e ficam cobertos por testes:

- **Retorno de erro detalhado:** a expressão rejeitada e os símbolos permitidos voltam ao modelo.
- **Diagnóstico de escala:** se o erro é um fator constante em todos os pontos (ex.: esqueceu o 2π),
  o veredito diz "forma certa, falta uma constante ≈ 2·π" e o laboratório testa a forma com uma constante livre.
- **Reparo dimensional:** se a fórmula não fecha a unidade, o laboratório tenta fechá-la com potências
  das constantes conhecidas (ex.: × G^(−1/2)). Nunca acrescenta variáveis.
- **Heurística de reserva:** quando o LLM falha 3 vezes, a heurística parte da melhor hipótese até ali
  (menor erro no pior conjunto: teste ou extremos).

## Como a heurística funciona (sem LLM)

Usa só ferramentas gerais do físico, sem conhecer nenhum problema:

1. **Lei de potência com unidade garantida:** regressão log-log restrita pela análise dimensional;
   ângulos ficam de fora (entram por funções trigonométricas).
2. **Grupos adimensionais (teorema Pi):** para cada variável suspeita, o menor produto adimensional
   que a contém — ex.: b/√(k·m), c·v0²/(m·g), r·t.
3. **Famílias de correção** sobre esses grupos, escolhidas por BIC: séries, exponenciais, racionais,
   trigonométricas, substituição v → v + c·w e relaxação "equilíbrio + (inicial − equilíbrio)·f".
4. **Melhora mínima exigida (ΔBIC ≥ 10).** Se nada melhora, para e diz que a família de funções
   não contém a lei — em vez de empilhar correções inúteis.

## Segurança e honestidade científica

- Texto de LLM **nunca** é executado: expressões passam por lista branca de tokens
  antes de virar SymPy. Os testes cobrem tentativas de injeção.
- Ajuste só com dados de exploração; teste e refutação são previsões puras.
- Lei de referência e respostas ficam fora do alcance dos agentes.
- "Aceita" significa "não refutada com esses experimentos e essa tolerância", não prova.

## Limitações da v0

- Domínio: leis empíricas em física com variáveis contínuas. Matemática pura
  (conjecturas, demonstrações) ainda não tem bancada.
- Heurística cobre leis de potência + correções em série/substituição; formas mais
  ricas dependem do LLM.
- Backend Ollama validado com Qwen3 8b real; backend Anthropic e busca no arXiv só testados com
  servidor simulado.
- Reconhecimento de constantes (ex.: "c0 ≈ 2π") é só sugestão numérica.

## Próximos passos sugeridos

1. Rodar com `--backend ollama` (Qwen3) e comparar com o heurístico: número de hipóteses, erro final, tempo.
2. Bancada de matemática: conjecturas sobre sequências inteiras e identidades combinatórias,
   verificáveis por força bruta, com tentativa de demonstração simbólica.
3. Pedir ao Teórico a **derivação simbólica** da lei aceita (ex.: série de c1, c2 do pêndulo)
   e conferi-la com SymPy — primeiro passo rumo à validação formal (Lean 4).
4. Modo "problema aberto": lei de referência ausente, e o sistema escolhe qual bancada investigar.

## Publicar no GitHub

```bash
git init && git add . && git commit -m "Daedalus Science v0"
gh repo create daedalus-science --private --source=. --push
```
