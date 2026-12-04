#!/usr/bin/env python3
"""CLI utility to create, list, show bootstrap, and revoke Qwen3-TTS API keys."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.security.auth import APIKeyStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage Qwen3-TTS API keys.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bootstrap", help="Ensure default client & admin API keys exist and print them.")
    sub.add_parser("list", help="List all registered API keys (metadata only).")

    p_create = sub.add_parser("create", help="Create a new API key.")
    p_create.add_argument("--name", required=True, help="Human-readable label for the key.")
    p_create.add_argument("--role", choices=["client", "admin"], default="client")
    p_create.add_argument("--rpm", type=int, default=None, help="Optional per-key rate limit (requests/min).")

    p_revoke = sub.add_parser("revoke", help="Revoke an API key by key_id.")
    p_revoke.add_argument("key_id", help="The key_id to revoke (e.g., key_a1b2c3d4e5f6).")

    args = parser.parse_args()
    settings = get_settings()
    store = APIKeyStore(
        secrets_dir=settings.resolved_secrets_dir,
        env_client_key=settings.api_key,
        env_admin_key=settings.admin_api_key,
    )

    if args.command == "bootstrap":
        creds = store.ensure_bootstrap_keys()
        print(json.dumps(creds, indent=2))
        return 0

    if args.command == "list":
        rows = [r.to_public_dict() for r in store.list_keys()]
        print(json.dumps(rows, indent=2))
        return 0

    if args.command == "create":
        rec, raw_key = store.create_key(
            name=args.name, role=args.role, rate_limit_rpm=args.rpm
        )
        out = rec.to_public_dict()
        out["api_key"] = raw_key
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "revoke":
        rec = store.revoke_key(args.key_id)
        if rec is None:
            print(f"Key '{args.key_id}' not found.", file=sys.stderr)
            return 1
        print(json.dumps(rec.to_public_dict(), indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
