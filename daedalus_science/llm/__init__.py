"""Clientes de modelos de linguagem (sem dependências externas: só urllib).

- anthropic: API da Anthropic (Claude). Requer ANTHROPIC_API_KEY.
- openai:    qualquer endpoint compatível com OpenAI Chat Completions
             (OpenAI, Ollama, LM Studio, vLLM...). Usa OPENAI_BASE_URL,
             OPENAI_API_KEY e DAEDALUS_MODEL.
- ollama:    modelo local via API nativa do Ollama (ex.: Qwen3). Controla o modo
             de raciocínio (think), o tamanho do contexto e força saída JSON.
             Usa OLLAMA_HOST (padrão http://localhost:11434).
- heuristic: sem modelo de linguagem (os agentes usam estratégias próprias).
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLMClient:
    name = "base"
    model = ""

    def complete(self, system: str, user: str, max_tokens: int = 1500) -> str:  # pragma: no cover
        raise NotImplementedError


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 120) -> dict:
    """POST JSON → JSON (ponto único de rede, fácil de simular nos testes)."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"content-type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"HTTP {exc.code} em {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"falha de conexão com {url}: {exc.reason}") from exc


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model: str | None = None):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("defina a variável de ambiente ANTHROPIC_API_KEY")
        self.model = model or os.environ.get("DAEDALUS_MODEL", "claude-sonnet-5-5")
        self.url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com") + "/v1/messages"

    def complete(self, system: str, user: str, max_tokens: int = 1500) -> str:
        data = _post_json(self.url, {
            "model": self.model, "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}],
        }, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class OpenAICompatibleClient(LLMClient):
    name = "openai"

    def __init__(self, model: str | None = None):
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("DAEDALUS_MODEL")
        if not self.model:
            raise LLMError("defina DAEDALUS_MODEL ou use --model (para Ollama prefira --backend ollama)")

    def complete(self, system: str, user: str, max_tokens: int = 1500) -> str:
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(self.base + "/chat/completions", {
            "model": self.model, "max_tokens": max_tokens, "temperature": 0.7,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }, headers)
        return data["choices"][0]["message"]["content"]


class OllamaClient(LLMClient):
    """Cliente da API nativa do Ollama (/api/chat).

    Por que não usar o endpoint compatível com OpenAI: nele não dá para
    desligar o raciocínio do Qwen3 de forma confiável, o contexto padrão é curto
    (o prompt seria cortado sem aviso) e não há saída JSON forçada.
    """
    name = "ollama"

    def __init__(self, model: str | None = None, think: bool = False, num_ctx: int = 8192, timeout: int = 900):
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.model = model or os.environ.get("DAEDALUS_MODEL", "qwen3:8b")
        self.think = think
        self.num_ctx = num_ctx
        self.timeout = timeout
        self._send_think = True  # alguns modelos não aceitam o campo "think"
        self.last_thinking = ""
        self.last_stats: dict = {}

    def _payload(self, system: str, user: str, max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.6,
                "num_ctx": self.num_ctx,
                # com raciocínio ligado, reserva tokens extras para o <think>
                "num_predict": max_tokens + (6000 if self.think else 0),
            },
        }
        if self._send_think:
            payload["think"] = self.think
        return payload

    def complete(self, system: str, user: str, max_tokens: int = 1500) -> str:
        url = self.host + "/api/chat"
        try:
            data = _post_json(url, self._payload(system, user, max_tokens), {}, timeout=self.timeout)
        except LLMError as exc:
            msg = str(exc)
            if "think" in msg.lower() and self._send_think:
                self._send_think = False  # modelo sem suporte a raciocínio: tenta de novo sem o campo
                data = _post_json(url, self._payload(system, user, max_tokens), {}, timeout=self.timeout)
            elif "falha de conexão" in msg:
                raise LLMError(f"{msg} — o Ollama está aberto? Rode 'ollama serve' ou abra o app do Ollama.") from exc
            elif "not found" in msg.lower():
                raise LLMError(f"{msg} — baixe o modelo antes: ollama pull {self.model}") from exc
            else:
                raise
        msg = data.get("message", {})
        self.last_thinking = msg.get("thinking", "") or ""
        self.last_stats = {
            "tokens_prompt": data.get("prompt_eval_count"),
            "tokens_resposta": data.get("eval_count"),
            "segundos": round((data.get("total_duration") or 0) / 1e9, 1),
        }
        if data.get("done_reason") == "length":
            raise LLMError("resposta cortada pelo limite de tokens (aumente o limite ou desligue --think)")
        return msg.get("content", "") or ""


def make_client(backend: str, model: str | None = None, think: bool = False, num_ctx: int = 8192,
                timeout: int = 900) -> LLMClient | None:
    if backend == "heuristic":
        return None
    if backend == "anthropic":
        return AnthropicClient(model)
    if backend == "openai":
        return OpenAICompatibleClient(model)
    if backend == "ollama":
        return OllamaClient(model, think=think, num_ctx=num_ctx, timeout=timeout)
    raise SystemExit(f"backend desconhecido: {backend} (use heuristic, ollama, anthropic ou openai)")


def strip_reasoning(text: str) -> str:
    """Remove blocos de raciocínio (<think>...</think>) que alguns modelos põem na resposta."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "</think>" in text:  # bloco aberto antes do início visível
        text = text.split("</think>", 1)[1]
    if "<think>" in text:  # bloco nunca fechado (resposta cortada)
        text = text.split("<think>", 1)[0]
    return text.strip()


def extract_json(text: str) -> dict:
    """Extrai o primeiro objeto JSON de uma resposta (tolera ```json ... ``` e <think>)."""
    text = strip_reasoning(text)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = m.group(1) if m else None
    if candidate is None:
        start = text.find("{")
        if start < 0:
            raise LLMError("resposta sem JSON")
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    break
    if candidate is None:
        raise LLMError("JSON incompleto na resposta")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMError(f"JSON inválido: {exc}") from exc
