"""Unlimited Self-Hosted API Key Manager for Navin AI (No Token Limits)."""

import json
import secrets
import time
from pathlib import Path
from typing import Dict, List, Optional

from config import API_DB_PATH


class APIKeyManager:
    def __init__(self, db_path: Path = API_DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            self._save({"keys": []})
            self.create_key(name="Default Navin AI Key", owner="Navin Admin")

    def _load(self) -> dict:
        try:
            return json.loads(self.db_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return {"keys": []}

    def _save(self, data: dict) -> None:
        self.db_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def create_key(self, name: str = "My App Key", owner: str = "Developer") -> dict:
        data = self._load()
        raw_key = "nv-" + secrets.token_urlsafe(24)
        entry = {
            "id": "key_" + secrets.token_hex(4),
            "name": name.strip() or "Navin API Key",
            "owner": owner.strip() or "Developer",
            "api_key": raw_key,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "active": True,
            "requests": 0,
            "token_limit": "UNLIMITED",
            "rate_limit": "UNLIMITED",
            "cost_per_token": 0,
        }
        data["keys"].insert(0, entry)
        self._save(data)
        return entry

    def list_keys(self) -> List[dict]:
        return self._load().get("keys", [])

    def revoke_key(self, key_id: str) -> bool:
        data = self._load()
        for item in data["keys"]:
            if item["id"] == key_id:
                item["active"] = False
                self._save(data)
                return True
        return False

    def verify_and_record(self, api_key: Optional[str]) -> Optional[dict]:
        """Accepts any active Navin key. No token limit is ever enforced."""
        if not api_key:
            return None
        data = self._load()
        for item in data["keys"]:
            if item["api_key"] == api_key and item.get("active", True):
                item["requests"] = item.get("requests", 0) + 1
                item["last_used"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self._save(data)
                return item
        return None
