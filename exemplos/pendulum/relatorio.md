# Relatório de investigação — Período de um pêndulo simples

- **Status:** concluída
- **Backend:** heuristic (modelo: -) · semente 0
- **Critério de aceitação:** erro RMS ≤ 0.50% e erro máximo ≤ 1.20% nos conjuntos de teste e de refutação, e nenhuma tendência sistemática nos resíduos (Spearman |ρ| ≥ 0,3 com p < 0,001).

## 1. Problema

Uma massa presa a um fio inextensível de comprimento L oscila num campo gravitacional uniforme g, solta do repouso com amplitude angular theta0. Mede-se o período T da oscilação. Sem atrito. Objetivo: descobrir a lei T = f(L, g, theta0, m) válida em toda a faixa de operação.

| Variável | Unidade | Faixa | Descrição |
|---|---|---|---|
| `L` | m | 0.1 – 3 | comprimento do fio |
| `g` | m/s^2 | 1.6 – 25 | aceleração da gravidade |
| `theta0` | rad | 0.05 – 1.5 | amplitude angular inicial |
| `m` | kg | 0.1 – 10 | massa do corpo |
| **`T` (alvo)** | s | medido | período da oscilação |

Ruído de medição: 0.2% (relativo).

## 2. Conhecimento consultado

- **Oscilações e não linearidade** — `notes/oscilacoes_nao_lineares.md`
- **Análise dimensional e teorema Pi de Buckingham** — `notes/analise_dimensional.md`
- **Método: hipótese, experimento, refutação** — `notes/metodo_cientifico.md`

## 3. Experimentos

- Exploração (usados no ajuste): **40**
- Teste fora da amostra (nunca usados no ajuste): **20**
- Refutação, desenhados pelo crítico (cumulativos): **80**

## 4. Hipóteses

| # | Hipótese | Origem | Dimensão | RMS teste | RMS refutação | Máx refutação | Veredito |
|---|---|---|---|---|---|---|---|
| H1 | `c0*L**(1/2)*g**(-1/2)` | heurística: lei de potência | ok | 4.360% | 6.306% | 10.046% | **REFUTADA** |
| H2 | `(c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2 + c2*theta0**4)` | heurística: correção guiada por resíduo | ok | 0.240% | 0.261% | 0.571% | **ACEITA** |

### H1 — REFUTADA

`T = c0*L**(1/2)*g**(-1/2)`

**Justificativa do teórico:** Hipótese inicial por lei de potência: regressão log-log nos dados exploratórios deu expoentes L≈+0.496, g≈-0.497, theta0≈+0.050, m≈-0.005; arredondados para frações simples: L^1/2, g^-1/2. Expoentes ≈ 0 indicam variáveis sem efeito aparente, descartadas: theta0, m.

**Verificação dimensional:** consistente

**Parâmetros ajustados:** `c0` = 6.58644 (forma fechada possível: (2/3)·π²)

**Crítica:** Crítico (sistemático): 40 experimentos nos cantos e extremos da faixa de operação, onde aproximações costumam falhar.

**Motivos do veredito:**
- erro RMS 4.36% no conjunto de teste (fora da amostra) > tolerância 0.50%
- erro máximo 9.35% no conjunto de teste (fora da amostra) > tolerância 1.20%
- erro RMS 6.31% no conjunto de refutação (extremos) > tolerância 0.50%
- erro máximo 10.05% no conjunto de refutação (extremos) > tolerância 1.20%
- resíduo com tendência sistemática em theta0 (Spearman ρ=-0.99)

![Resíduos H1](figuras/H1_residuos.png)

### H2 — ACEITA

`T = (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2 + c2*theta0**4)`

**Justificativa do teórico:** A hipótese anterior (c0*L**(1/2)*g**(-1/2)) foi refutada e o resíduo mostrou tendência sistemática em theta0. Testei 6 formas candidatas de correção nos dados exploratórios; a de menor BIC foi a correção multiplicativa em série de theta0 (já adimensional), potências [2, 4] (erro RMS de ajuste 0.214%). Melhores candidatas: (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2 + c2*theta0**4) → BIC -480.6; (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**1 + c2*theta0**2) → BIC -480.5; (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2) → BIC -479.7; (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2 + c2*theta0**4 + c3*theta0**6) → BIC -477.5.

**Verificação dimensional:** consistente

**Parâmetros ajustados:** `c0` = 6.27145 (forma fechada possível: 2·π), `c1` = 0.0668028, `c2` = 0.00212273

**Crítica:** Crítico (sistemático): 40 experimentos nos cantos e extremos da faixa de operação, onde aproximações costumam falhar.

**Motivos do veredito:** passou em todos os critérios; resíduos compatíveis com ruído de medição.

![Resíduos H2](figuras/H2_residuos.png)

## 5. Conclusão

Lei aceita: T = (c0*L**(1/2)*g**(-1/2))*(1 + c1*theta0**2 + c2*theta0**4) com c0=6.27145, c1=0.0668028, c2=0.00212273. Sobreviveu a 80 experimentos de refutação e 20 de teste.

Justificativa: a hipótese H2 foi ajustada só com os dados de exploração e previu, sem reajuste, os conjuntos de teste e de refutação dentro do erro de medição; os resíduos não mostram tendência em nenhuma variável. As hipóteses anteriores (H1) foram descartadas pelos motivos listados na seção 4.

## 6. Avaliação contra a lei de referência (benchmark)

A lei de referência ficou **oculta** dos agentes durante toda a investigação; ela só é usada aqui.

- Referência: `4*sqrt(L/g)*elliptic_k(sin(theta0/2)**2)`
- 400 pontos novos sem ruído: erro RMS 0.106%, erro máximo 0.260%

## 7. Limitações

- Validade restrita à faixa de operação experimentada; extrapolação não foi verificada.
- Aceitar uma lei significa "não refutada com estes experimentos e esta tolerância", não prova.
- Formas fechadas sugeridas para constantes são coincidências numéricas a confirmar teoricamente.
