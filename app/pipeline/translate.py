"""Segment translation with a provider chain: LLM -> Google (free endpoint) -> identity."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence
from urllib.parse import quote

import httpx

from ..schemas import language_name

GOOGLE_ENDPOINT = "https://translate.googleapis.com/translate_a/single"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"

SYSTEM_PROMPT = """You are a professional dubbing translator for YouTube videos.
Translate every numbered line into {target} ({target_name}).
Rules:
- Translate meaning and intent, not word for word. Write natural spoken language for voice-over.
- Keep exactly one output line per input line, in the same order.
- Keep names, brands, numbers, units and code identifiers unchanged.
- Match the original speaking length: do not expand a line by more than about 15%.
- If a line is already in {target}, return it unchanged.
- Never add explanations, notes, quotes, romanisation or language tags.
Return strict JSON only: {{"lines": [{{"i": <index>, "text": "<translation>"}}]}}"""


class TranslationError(RuntimeError):
    pass


@dataclass
class TranslationResult:
    texts: list[str]
    provider: str
    detected: str | None = None


class Translator:
    name = "base"

    def translate(
        self,
        texts: Sequence[str],
        source_lang: str,
        target_lang: str,
        context: str | None = None,
    ) -> TranslationResult:
        raise NotImplementedError


class IdentityTranslator(Translator):
    name = "identity"

    def translate(self, texts, source_lang, target_lang, context=None) -> TranslationResult:
        return TranslationResult(list(texts), self.name)


class GoogleTranslator(Translator):
    """Keyless public endpoint; good fallback, no glossary/context control."""

    name = "google"

    def __init__(self, *, timeout: float = 20.0, workers: int = 4):
        self.timeout = timeout
        self.workers = workers

    def _one(self, client: httpx.Client, text: str, sl: str, tl: str) -> tuple[str, str | None]:
        params = {"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": text}
        response = client.get(GOOGLE_ENDPOINT, params=params, headers={"User-Agent": UA})
        response.raise_for_status()
        payload = response.json()
        translated = "".join(part[0] for part in payload[0] if part and part[0])
        detected = payload[2] if len(payload) > 2 and isinstance(payload[2], str) else None
        return translated.strip(), detected

    def translate(self, texts, source_lang, target_lang, context=None) -> TranslationResult:
        sl = "auto" if source_lang in ("auto", "", None) else source_lang
        out: list[str] = [""] * len(texts)
        detected: str | None = None
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            def work(pair):
                idx, text = pair
                try:
                    return idx, *self._one(client, text, sl, target_lang)
                except Exception:
                    return idx, "", None

            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for idx, translated, det in pool.map(work, list(enumerate(texts))):
                    out[idx] = translated
                    detected = detected or det
        if not any(out):
            raise TranslationError("Google translate returned nothing")
        missing = [i for i, text in enumerate(out) if not text.strip()]
        for i in missing:
            out[i] = texts[i]
        return TranslationResult(out, self.name, detected)


class LLMTranslator(Translator):
    """Any OpenAI-compatible /chat/completions endpoint."""

    name = "llm"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        batch_size: int = 20,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout

    def _chat(self, messages: list[dict]) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload, headers=headers)
            if response.status_code == 400:
                payload.pop("response_format", None)
                response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _parse(content: str, expected: int) -> list[str]:
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            raise TranslationError("translator did not return JSON")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise TranslationError(f"invalid translation JSON: {exc}") from exc
        lines = payload.get("lines") or payload.get("translations") or []
        mapped: dict[int, str] = {}
        for item in lines:
            if isinstance(item, dict) and "text" in item:
                idx = item.get("i", item.get("index"))
                if idx is None:
                    continue
                mapped[int(idx)] = str(item["text"]).strip()
        if len(mapped) < expected:
            raise TranslationError(f"translator returned {len(mapped)}/{expected} lines")
        return [mapped[i] for i in range(expected)]

    def translate(self, texts, source_lang, target_lang, context=None) -> TranslationResult:
        results: list[str] = []
        system = SYSTEM_PROMPT.format(
            target=target_lang, target_name=language_name(target_lang)
        )
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            user_parts = []
            if context:
                user_parts.append(f"Context (previous lines, do not translate):\n{context}")
            user_parts.append(
                "Lines to translate:\n"
                + json.dumps(
                    [{"i": i, "text": text} for i, text in enumerate(batch)],
                    ensure_ascii=False,
                )
            )
            content = self._chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "\n\n".join(user_parts)},
                ]
            )
            results.extend(self._parse(content, len(batch)))
        return TranslationResult(results, self.name)


class ChainTranslator(Translator):
    def __init__(self, providers: list[Translator], log: Callable[[str], None] | None = None):
        if not providers:
            providers = [IdentityTranslator()]
        self.providers = providers
        self.log = log or (lambda msg: None)
        self.name = "+".join(p.name for p in providers)

    def translate(self, texts, source_lang, target_lang, context=None) -> TranslationResult:
        last_error: Exception | None = None
        for provider in self.providers:
            try:
                result = provider.translate(texts, source_lang, target_lang, context)
                if any(text.strip() for text in result.texts):
                    if provider.name != self.providers[0].name:
                        self.log(f"translated with fallback provider '{provider.name}'")
                    return result
            except Exception as exc:
                last_error = exc
                self.log(f"translator '{provider.name}' failed: {exc}")
        if last_error:
            self.log("all translators failed, keeping the original text")
        return TranslationResult(list(texts), "identity")


def build_translator(settings, log: Callable[[str], None] | None = None) -> ChainTranslator:
    mode = (settings.translator or "auto").lower()
    llm = None
    if settings.llm_api_key:
        llm = LLMTranslator(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
        )
    google = GoogleTranslator()
    identity = IdentityTranslator()

    if mode == "llm":
        providers = [llm] if llm else []
        if not providers:
            raise TranslationError("VOXTUBE_TRANSLATOR=llm but VOXTUBE_LLM_API_KEY is empty")
        providers.append(google)
    elif mode == "google":
        providers = [google]
    elif mode == "identity":
        providers = [identity]
    else:
        providers = ([llm] if llm else []) + [google, identity]
    return ChainTranslator([p for p in providers if p], log=log)


def translate_segments(
    segments,
    *,
    translator: Translator,
    source_lang: str,
    target_lang: str,
    log: Callable[[str], None],
    on_progress: Callable[[float], None] | None = None,
) -> tuple[list[str], str | None]:
    """Translate segment texts, batching for context and progress."""
    texts = [segment.text for segment in segments]
    if not texts:
        return [], None

    batch_size = 20
    translations: list[str] = []
    detected: str | None = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        context = " ".join(translations[-2:]) if translations else None
        result = translator.translate(batch, source_lang, target_lang, context=context)
        detected = detected or result.detected
        translations.extend(result.texts)
        if on_progress:
            on_progress(min(1.0, (start + len(batch)) / len(texts)))
        log(f"translated {min(start + len(batch), len(texts))}/{len(texts)} segments")

    cleaned = []
    for original, translated in zip(texts, translations):
        value = (translated or "").strip()
        cleaned.append(value or original)
    return cleaned, detected
