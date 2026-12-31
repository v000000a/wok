"""Model provider abstraction for Vector: local wok, OpenAI, Gemini, OpenRouter."""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


class Provider:
    name: str = "base"
    def chat(self, messages: list[dict], **kw) -> str:
        raise NotImplementedError
    def available(self) -> bool:
        return True


class LocalWokProvider(Provider):
    name = "wok (local)"
    def __init__(self, ckpt_path: str = "", **kw):
        self.ckpt_path = ckpt_path
    def chat(self, messages, **kw):
        return "[local wok model not yet wired — coming with wok 100M release]"
    def available(self):
        return True


class OpenAIProvider(Provider):
    name = "OpenAI (ChatGPT)"
    def __init__(self, api_key: str = "", model: str = "gpt-4o", **kw):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
    def chat(self, messages, **kw):
        if not self.api_key:
            return "[set OPENAI_API_KEY]"
        data = {"model": self.model, "messages": messages}
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(data).encode(), headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    def available(self):
        return bool(self.api_key)


class GeminiProvider(Provider):
    name = "Google Gemini"
    def __init__(self, api_key: str = "", model: str = "gemini-flash-latest", **kw):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model
    def chat(self, messages, **kw):
        if not self.api_key:
            return "[set GEMINI_API_KEY]"
        # Convert to Gemini format
        contents = []
        for m in messages:
            role = "user" if m["role"] in ("user", "tool") else "model"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        data = {"contents": contents}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(data).encode(),
                                    headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["candidates"][0]["content"]["parts"][0]["text"]
    def available(self):
        return bool(self.api_key)


class OpenRouterProvider(Provider):
    name = "OpenRouter"
    def __init__(self, api_key: str = "", model: str = "openai/gpt-4o", **kw):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.model = model
    def chat(self, messages, **kw):
        if not self.api_key:
            return "[set OPENROUTER_API_KEY]"
        data = {"model": self.model, "messages": messages}
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(data).encode(), headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/andrew/wok"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    def available(self):
        return bool(self.api_key)


# Available models per provider
MODELS = {
    "wok": ["wok-100m (local)"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo", "o1", "o1-mini"],
    "gemini": ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-pro-latest"],
    "openrouter": ["openai/gpt-4o", "anthropic/claude-3.5-sonnet", "google/gemini-pro-1.5",
                   "meta-llama/llama-3.1-70b-instruct", "mistralai/mistral-large"],
}

PROVIDERS = {
    "wok": LocalWokProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "openrouter": OpenRouterProvider,
}

def create(provider_id: str, **kw) -> Provider:
    cls = PROVIDERS.get(provider_id, LocalWokProvider)
    return cls(**kw)
