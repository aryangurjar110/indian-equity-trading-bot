"""Encrypted local credential vault using Fernet symmetric encryption (AES-128-CBC + HMAC-SHA256)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

from ..core.config import settings

logger = logging.getLogger("apexquant.api.credentials")


class EncryptedCredentialVault:
    """Stores broker and AI credentials encrypted on disk without plaintext secrets."""

    def __init__(
        self,
        vault_path: Optional[Path] = None,
        key_path: Optional[Path] = None,
    ) -> None:
        base_dir = settings.data_dir
        self.vault_path = vault_path or (base_dir / ".groww_credentials.enc")
        if key_path is not None:
            self.key_path = key_path
        else:
            env_key_path = os.getenv("APEXQUANT_VAULT_KEY_PATH", "").strip()
            isolated_default = Path(env_key_path) if env_key_path else (Path.home() / ".apexquant" / ".vault.key")
            legacy_key_path = base_dir / ".vault.key"
            # Separate symmetric key from encrypted ciphertext directory; read legacy data/.vault.key ONLY if pre-existing
            if not isolated_default.exists() and legacy_key_path.exists() and self.vault_path.exists():
                self.key_path = legacy_key_path
            else:
                self.key_path = isolated_default

    def _get_or_create_fernet(self) -> Fernet:
        env_key = os.getenv("APEXQUANT_VAULT_KEY", "").strip()
        if env_key:
            try:
                return Fernet(env_key.encode("utf-8"))
            except Exception:
                derived = base64.urlsafe_b64encode(hashlib.sha256(env_key.encode("utf-8")).digest())
                return Fernet(derived)

        if self.key_path.exists():
            raw = self.key_path.read_bytes().strip()
            return Fernet(raw)

        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        key = Fernet.generate_key()
        self.key_path.write_bytes(key)
        try:
            os.chmod(self.key_path, 0o600)
        except OSError:
            pass
        return Fernet(key)

    def save_credentials(self, payload: Dict[str, Any]) -> None:
        """Encrypts and atomically persists non-empty credential fields."""
        existing = self.load_credentials()
        merged = {**existing}
        for k, v in payload.items():
            if v is not None and str(v).strip() != "":
                merged[k] = str(v).strip()

        fernet = self._get_or_create_fernet()
        token = fernet.encrypt(json.dumps(merged).encode("utf-8"))
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.vault_path.with_suffix(".tmp")
        tmp.write_bytes(token)
        tmp.replace(self.vault_path)
        try:
            os.chmod(self.vault_path, 0o600)
        except OSError:
            pass

    def load_credentials(self) -> Dict[str, str]:
        """Decrypts saved credentials, returning empty dict if absent or unreadable."""
        if not self.vault_path.exists():
            return {}
        try:
            fernet = self._get_or_create_fernet()
            raw = self.vault_path.read_bytes()
            decrypted = fernet.decrypt(raw)
            parsed = json.loads(decrypted.decode("utf-8"))
            return {str(k): str(v) for k, v in parsed.items() if v}
        except (InvalidToken, ValueError, OSError) as exc:
            logger.warning("Credential vault unreadable or key rotated: %s", exc)
            return {}

    def clear_groww_credentials(self) -> None:
        """Removes only Groww credentials from the vault while keeping non-Groww settings."""
        existing = self.load_credentials()
        if not existing:
            return
        for k in ("groww_api_key", "groww_api_secret", "groww_access_token", "groww_totp_secret"):
            existing.pop(k, None)
        if not existing:
            self.clear_all()
            return
        fernet = self._get_or_create_fernet()
        token = fernet.encrypt(json.dumps(existing).encode("utf-8"))
        tmp = self.vault_path.with_suffix(".tmp")
        tmp.write_bytes(token)
        tmp.replace(self.vault_path)

    def clear_all(self) -> None:
        """Deletes the encrypted credential vault file from disk."""
        try:
            if self.vault_path.exists():
                self.vault_path.unlink()
        except OSError as exc:
            logger.warning("Could not remove vault file: %s", exc)

    @staticmethod
    def mask_value(value: Optional[str]) -> str:
        """Returns a non-sensitive masked preview showing at most the last 4 characters."""
        clean = (value or "").strip()
        if not clean:
            return ""
        if len(clean) <= 6:
            return "*" * len(clean)
        return f"{'*' * min(12, len(clean) - 4)}{clean[-4:]}"
