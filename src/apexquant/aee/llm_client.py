"""Strict Real LLM Client for ApexQuant AEE (zero mock or heuristic fallback)."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional, Type, TypeVar

from pydantic import BaseModel

from ..api.credentials import EncryptedCredentialVault
from ..core.config import settings

logger = logging.getLogger("apexquant.aee.llm")
T = TypeVar("T", bound=BaseModel)


class AEELLMUnavailableError(RuntimeError):
    """Raised whenever the configured real LLM provider cannot be reached or lacks credentials."""


class AEELiveLLMClient:
    """Google GenAI structured client that strictly fails closed when unavailable."""

    provider_name = "google-genai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self._explicit_key = api_key
        env_aee_model = os.getenv("AEE_GEMINI_MODEL", "").strip()
        cfg_model = settings.ai.model_name
        self.model_name = model_name or env_aee_model or (
            "gemini-2.5-flash" if cfg_model == "gemini-3.6-flash" else cfg_model
        )
        self._injected_client = client
        self._client: Any = client
        self._verified_online: Optional[bool] = True if client is not None else None
        self.last_error: str = ""
        self.last_checked_at: Optional[float] = None
        self.total_calls: int = 0
        self.failed_calls: int = 0
        self.total_tokens: int = 0
        self._resolve_client()

    def _resolve_api_key(self) -> str:
        if self._explicit_key is not None:
            return self._explicit_key.strip()
        env_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
            or (settings.ai.api_key or "").strip()
        )
        if env_key:
            return env_key
        try:
            vault = EncryptedCredentialVault().load_credentials()
            return str(vault.get("gemini_api_key", "") or "").strip()
        except Exception as exc:
            logger.debug("Encrypted vault unavailable while resolving LLM key: %s", exc)
            return ""

    def _resolve_client(self) -> None:
        if self._injected_client is not None:
            self._client = self._injected_client
            return
        key = self._resolve_api_key()
        if not key:
            self._client = None
            self._verified_online = False
            self.last_error = "Gemini API credentials unavailable (GEMINI_API_KEY / GOOGLE_API_KEY not configured)."
            return
        try:
            from google import genai

            self._client = genai.Client(api_key=key)
            if self._verified_online is False and "credentials unavailable" in self.last_error:
                self._verified_online = None
                self.last_error = ""
        except Exception as exc:
            self._client = None
            self._verified_online = False
            self.last_error = f"Failed to initialize google.genai client: {exc}"

    def is_configured(self) -> bool:
        self._resolve_client()
        return self._client is not None

    def availability_status(self) -> Dict[str, Any]:
        configured = self.is_configured()
        if not configured:
            status = "UNAVAILABLE"
        elif self._verified_online is True:
            status = "OPERATIONAL"
        elif self._verified_online is False:
            status = "UNAVAILABLE"
        else:
            status = "CONFIGURED_UNVERIFIED"
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "configured": configured,
            "verified_online": self._verified_online,
            "status": status,
            "available": status != "UNAVAILABLE",
            "last_error": self.last_error or None,
            "total_calls": self.total_calls,
            "failed_calls": self.failed_calls,
            "total_tokens": self.total_tokens,
        }

    def _candidate_models(self) -> list[str]:
        cands = [self.model_name]
        if self._injected_client is None:
            for alt in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-pro"):
                if alt not in cands:
                    cands.append(alt)
        return cands

    def verify_connectivity(self) -> bool:
        """Executes a minimal live LLM ping; sets UNAVAILABLE if credentials fail or offline."""
        if not self.is_configured():
            return False
        t0 = time.monotonic()
        last_exc: Optional[Exception] = None
        for idx, cand_model in enumerate(self._candidate_models()):
            self.total_calls += 1
            self.last_checked_at = time.time()
            try:
                resp = self._client.models.generate_content(
                    model=cand_model,
                    contents="Reply with exact token READY.",
                )
                text = (getattr(resp, "text", "") or "").strip()
                if not text:
                    raise RuntimeError("Empty response from Gemini API.")
                self.model_name = cand_model
                self._verified_online = True
                self.last_error = ""
                return True
            except Exception as exc:
                self.failed_calls += 1
                last_exc = exc
                err_txt = str(exc)
                transient = any(tok in err_txt for tok in ("503", "429", "UNAVAILABLE", "RemoteProtocolError"))
                if not transient or idx == len(self._candidate_models()) - 1:
                    break
                time.sleep(1.0)
        self._verified_online = False
        self.last_error = f"LLM connectivity check failed ({time.monotonic() - t0:.2f}s): {last_exc}"
        return False

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_schema: Type[T],
        max_tokens_budget: int = 24000,
    ) -> tuple[T, int]:
        """Requests structured JSON matching `response_schema` from the real LLM provider."""
        if not self.is_configured():
            raise AEELLMUnavailableError(self.last_error or "LLM credentials unavailable.")

        est_in_tokens = max(1, (len(prompt) + len(system_prompt)) // 4)
        if est_in_tokens > max_tokens_budget:
            raise AEELLMUnavailableError(
                f"Prompt token estimate ({est_in_tokens}) exceeds cycle budget ({max_tokens_budget})."
            )

        candidates = self._candidate_models()

        last_exc: Optional[Exception] = None
        for idx, cand_model in enumerate(candidates):
            self.total_calls += 1
            try:
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                )
                resp = self._client.models.generate_content(
                    model=cand_model,
                    contents=prompt,
                    config=cfg,
                )
                raw_text = (getattr(resp, "text", "") or "").strip()
                usage = getattr(resp, "usage_metadata", None)
                tok_total = int(getattr(usage, "total_token_count", 0) or 0) if usage else 0
                if tok_total <= 0:
                    tok_total = est_in_tokens + max(1, len(raw_text) // 4)
                self.total_tokens += tok_total

                parsed = _parse_json_model(raw_text, response_schema)
                self.model_name = cand_model
                self._verified_online = True
                self.last_error = ""
                return parsed, tok_total
            except Exception as exc:
                self.failed_calls += 1
                last_exc = exc
                err_txt = str(exc)
                transient = any(code in err_txt for code in ("503", "429", "UNAVAILABLE", "RemoteProtocolError"))
                if not transient or idx == len(candidates) - 1:
                    break
                time.sleep(1.5)

        msg = str(last_exc) if last_exc else "Unknown LLM error"
        self._verified_online = False
        self.last_error = msg[:500]
        raise AEELLMUnavailableError(f"Real LLM call failed: {msg}") from last_exc


def _parse_json_model(raw_text: str, schema: Type[T]) -> T:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return schema.model_validate_json(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM did not return valid JSON for {schema.__name__}: {cleaned[:240]}") from None
        payload = json.loads(match.group(0))
        return schema.model_validate(payload)
