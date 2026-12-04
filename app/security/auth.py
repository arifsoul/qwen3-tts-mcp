"""Production API Key Store with SHA-256 hashing, constant-time checks, and bootstrap."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

logger = logging.getLogger(__name__)

RoleType = Literal["client", "admin"]


@dataclass
class APIKeyRecord:
    key_id: str
    name: str
    role: RoleType
    prefix: str
    key_hash: str
    created_at: str
    revoked: bool = False
    rate_limit_rpm: Optional[int] = None

    def to_public_dict(self) -> Dict[str, object]:
        return {
            "key_id": self.key_id,
            "name": self.name,
            "role": self.role,
            "prefix": self.prefix,
            "created_at": self.created_at,
            "revoked": self.revoked,
            "rate_limit_rpm": self.rate_limit_rpm,
        }


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_raw_key(role: RoleType = "client") -> str:
    prefix = "qtts_admin_" if role == "admin" else "qtts_live_"
    return f"{prefix}{secrets.token_urlsafe(32)}"


def _write_secure_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class APIKeyStore:
    """Thread-safe persistent API key store backed by JSON + optional env keys."""

    def __init__(
        self,
        secrets_dir: Path,
        env_client_key: Optional[str] = None,
        env_admin_key: Optional[str] = None,
    ) -> None:
        self.secrets_dir = Path(secrets_dir)
        self.secrets_dir.mkdir(parents=True, exist_ok=True)
        self.keys_file = self.secrets_dir / "api_keys.json"
        self.bootstrap_file = self.secrets_dir / "bootstrap_credentials.json"
        self._lock = threading.RLock()
        self._records: Dict[str, APIKeyRecord] = {}
        self._env_records: List[APIKeyRecord] = []

        self._load_disk()
        self._register_env_keys(env_client_key, env_admin_key)

    def _load_disk(self) -> None:
        if not self.keys_file.exists():
            self._records = {}
            return
        try:
            data = json.loads(self.keys_file.read_text(encoding="utf-8"))
            records: Dict[str, APIKeyRecord] = {}
            for item in data.get("keys", []):
                rec = APIKeyRecord(**item)
                records[rec.key_id] = rec
            self._records = records
        except Exception as exc:
            logger.error("Failed to load %s: %s", self.keys_file, exc)
            self._records = {}

    def _save_disk(self) -> None:
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "keys": [asdict(r) for r in self._records.values()],
        }
        _write_secure_json(self.keys_file, payload)

    def _register_env_keys(
        self,
        env_client_key: Optional[str],
        env_admin_key: Optional[str],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if env_client_key and env_client_key.strip():
            raw = env_client_key.strip()
            self._env_records.append(
                APIKeyRecord(
                    key_id="env-client",
                    name="Environment Client Key",
                    role="client",
                    prefix=raw[:14] + "...",
                    key_hash=_hash_key(raw),
                    created_at=now,
                    revoked=False,
                )
            )
        if env_admin_key and env_admin_key.strip():
            raw = env_admin_key.strip()
            self._env_records.append(
                APIKeyRecord(
                    key_id="env-admin",
                    name="Environment Admin Key",
                    role="admin",
                    prefix=raw[:14] + "...",
                    key_hash=_hash_key(raw),
                    created_at=now,
                    revoked=False,
                )
            )

    def ensure_bootstrap_keys(self) -> Dict[str, str]:
        """
        Ensure at least one active client key and one active admin key exist.
        Returns available bootstrap credentials (from env, existing bootstrap file, or newly created).
        """
        with self._lock:
            existing_bootstrap: Dict[str, str] = {}
            if self.bootstrap_file.exists():
                try:
                    existing_bootstrap = json.loads(
                        self.bootstrap_file.read_text(encoding="utf-8")
                    )
                except Exception:
                    existing_bootstrap = {}

            active_clients = [
                r
                for r in (*self._records.values(), *self._env_records)
                if r.role == "client" and not r.revoked
            ]
            active_admins = [
                r
                for r in (*self._records.values(), *self._env_records)
                if r.role == "admin" and not r.revoked
            ]

            changed = False
            if not active_clients:
                _, raw_client = self.create_key(name="colab-default-client", role="client")
                existing_bootstrap["api_key"] = raw_client
                changed = True
            elif "api_key" not in existing_bootstrap:
                env_client = os.getenv("TTS_API_KEY")
                if env_client:
                    existing_bootstrap["api_key"] = env_client

            if not active_admins:
                _, raw_admin = self.create_key(name="colab-default-admin", role="admin")
                existing_bootstrap["admin_api_key"] = raw_admin
                changed = True
            elif "admin_api_key" not in existing_bootstrap:
                env_admin = os.getenv("TTS_ADMIN_API_KEY")
                if env_admin:
                    existing_bootstrap["admin_api_key"] = env_admin

            if changed or (existing_bootstrap and not self.bootstrap_file.exists()):
                existing_bootstrap["updated_at"] = datetime.now(timezone.utc).isoformat()
                _write_secure_json(self.bootstrap_file, existing_bootstrap)

            return existing_bootstrap

    def create_key(
        self,
        name: str,
        role: RoleType = "client",
        rate_limit_rpm: Optional[int] = None,
    ) -> Tuple[APIKeyRecord, str]:
        with self._lock:
            raw_key = generate_raw_key(role)
            key_id = f"key_{secrets.token_hex(6)}"
            record = APIKeyRecord(
                key_id=key_id,
                name=name,
                role=role,
                prefix=raw_key[:16] + "...",
                key_hash=_hash_key(raw_key),
                created_at=datetime.now(timezone.utc).isoformat(),
                revoked=False,
                rate_limit_rpm=rate_limit_rpm,
            )
            self._records[key_id] = record
            self._save_disk()
            return record, raw_key

    def list_keys(self) -> List[APIKeyRecord]:
        with self._lock:
            return list(self._env_records) + list(self._records.values())

    def revoke_key(self, key_id: str) -> Optional[APIKeyRecord]:
        with self._lock:
            rec = self._records.get(key_id)
            if rec is None:
                return None
            rec.revoked = True
            self._save_disk()
            return rec

    def verify(self, raw_key: Optional[str]) -> Optional[APIKeyRecord]:
        if not raw_key:
            return None
        candidate_hash = _hash_key(raw_key.strip())
        with self._lock:
            for rec in (*self._env_records, *self._records.values()):
                if rec.revoked:
                    continue
                if hmac.compare_digest(rec.key_hash, candidate_hash):
                    return rec
        return None
