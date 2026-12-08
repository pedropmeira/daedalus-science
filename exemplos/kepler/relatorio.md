# Relatório de investigação — Período orbital de um sistema de dois corpos

- **Status:** concluída
- **Backend:** heuristic (modelo: -) · semente 0
- **Critério de aceitação:** erro RMS ≤ 0.50% e erro máximo ≤ 1.20% nos conjuntos de teste e de refutação, e nenhuma tendência sistemática nos resíduos (Spearman |ρ| ≥ 0,3 com p < 0,001).

## 1. Problema

Dois corpos de massas M (principal) e m (companheiro) orbitam um ao outro sob gravitação newtoniana. A órbita relativa tem semieixo maior a e excentricidade e. Mede-se o período orbital T. Objetivo: descobrir a lei T = f(a, M, m, e) válida em toda a faixa de operação.

| Variável | Unidade | Faixa | Descrição |
|---|---|---|---|
| `a` | UA | 0.3 – 30 | semieixo maior da órbita relativa |
| `M` | M_sol | 1 – 10 | massa do corpo principal |
| `m` | M_sol | 0.01 – 1 | massa do corpo companheiro |
| `e` | - | 0 – 0.7 | excentricidade da órbita |
| `G` (constante) | UA^3/(M_sol·ano^2) | 39.4784 | constante gravitacional |
| **`T` (alvo)** | ano | medido | período orbital |

Ruído de medição: 0.2% (relativo).

## 2. Conhecimento consultado

- **Gravitação e órbitas** — `notes/gravitacao.md`
- **Análise dimensional e teorema Pi de Buckingham** — `notes/analise_dimensional.md`
- **Método: hipótese, experimento, refutação** — `notes/metodo_cientifico.md`

## 3. Experimentos

- Exploração (usados no ajuste): **40**
- Teste fora da amostra (nunca usados no ajuste): **20**
- Refutação, desenhados pelo crítico (cumulativos): **80**

## 4. Hipóteses

| # | Hipótese | Origem | Dimensão | RMS teste | RMS refutação | Máx refutação | Veredito |
|---|---|---|---|---|---|---|---|
| H1 | `c0*a**(3/2)*M**(-1/2)*G**(-1/2)` | heurística: lei de potência | ok | 4.265% | 12.223% | 35.673% | **REFUTADA** |
| H2 | `a**(3/2)*c0/(sqrt(G)*sqrt(M + c1*m))` | heurística: correção guiada por resíduo | ok | 0.218% | 0.206% | 0.496% | **ACEITA** |

### H1 — REFUTADA

`T = c0*a**(3/2)*M**(-1/2)*G**(-1/2)`

**Justificativa do teórico:** Hipótese inicial por lei de potência: regressão log-log nos dados exploratórios deu expoentes a≈+1.500, M≈-0.472, m≈-0.027; arredondados para frações simples: a^3/2, M^-1/2. Expoentes ≈ 0 indicam variáveis sem efeito aparente, descartadas: m. Para fechar a dimensão do alvo foram incluídas as constantes: G^-1/2.

**Verificação dimensional:** consistente

**Parâmetros ajustados:** `c0` = 6.01068 (forma fechada possível: 6)

**Crítica:** Crítico (sistemático): 40 experimentos nos cantos e extremos da faixa de operação, onde aproximações costumam falhar.

**Motivos do veredito:**
- erro RMS 4.27% no conjunto de teste (fora da amostra) > tolerância 0.50%
- erro máximo 14.27% no conjunto de teste (fora da amostra) > tolerância 1.20%
- erro RMS 12.22% no conjunto de refutação (extremos) > tolerância 0.50%
- erro máximo 35.67% no conjunto de refutação (extremos) > tolerância 1.20%
- resíduo com tendência sistemática em m (Spearman ρ=+0.90)

![Resíduos H1](figuras/H1_residuos.png)

### H2 — ACEITA

`T = a**(3/2)*c0/(sqrt(G)*sqrt(M + c1*m))`

**Justificativa do teórico:** A hipótese anterior (c0*a**(3/2)*M**(-1/2)*G**(-1/2)) foi refutada e o resíduo mostrou tendência sistemática em m. Testei 7 formas candidatas de correção nos dados exploratórios; a de menor BIC foi a substituição M → (M + c1·m): m atua somado a M (erro RMS de ajuste 0.231%). Melhores candidatas: a**(3/2)*c0/(sqrt(G)*sqrt(M + c1*m)) → BIC -478.4; (c0*a**(3/2)*M**(-1/2)*G**(-1/2))*(1 + c1*(m/M)**1 + c2*(m/M)**2) → BIC -477.2; (c0*a**(3/2)*M**(-1/2)*G**(-1/2))*(1 + c1*(m/M)**1 + c2*(m/M)**2 + c3*(m/M)**3) → BIC -474.3; (c0*a**(3/2)*M**(-1/2)*G**(-1/2))*(1 + c1*(m/M)**1) → BIC -385.1.

**Verificação dimensional:** consistente

**Parâmetros ajustados:** `c0` = 6.27964 (forma fechada possível: 2·π), `c1` = 1.00072 (forma fechada possível: 1)

**Crítica:** Crítico (sistemático): 40 experimentos nos cantos e extremos da faixa de operação, onde aproximações costumam falhar.

**Motivos do veredito:** passou em todos os critérios; resíduos compatíveis com ruído de medição.

![Resíduos H2](figuras/H2_residuos.png)

## 5. Conclusão

Lei aceita: T = a**(3/2)*c0/(sqrt(G)*sqrt(M + c1*m)) com c0=6.27964, c1=1.00072. Sobreviveu a 80 experimentos de refutação e 20 de teste.

Justificativa: a hipótese H2 foi ajustada só com os dados de exploração e previu, sem reajuste, os conjuntos de teste e de refutação dentro do erro de medição; os resíduos não mostram tendência em nenhuma variável. As hipóteses anteriores (H1) foram descartadas pelos motivos listados na seção 4.

## 6. Avaliação contra a lei de referência (benchmark)

A lei de referência ficou **oculta** dos agentes durante toda a investigação; ela só é usada aqui.

- Referência: `2*pi*sqrt(a**3/(G*(M+m)))`
- 400 pontos novos sem ruído: erro RMS 0.059%, erro máximo 0.074%

## 7. Limitações

- Validade restrita à faixa de operação experimentada; extrapolação não foi verificada.
- Aceitar uma lei significa "não refutada com estes experimentos e esta tolerância", não prova.
- Formas fechadas sugeridas para constantes são coincidências numéricas a confirmar teoricamente.
