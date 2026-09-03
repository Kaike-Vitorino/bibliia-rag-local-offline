from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import requests
from fastapi import HTTPException, status

from app.config import Settings
from app.services.cache import TTLCache


@dataclass(frozen=True)
class UserContext:
    id: str
    username: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


LOCAL_ADMIN = UserContext(id="local", username="local", role="admin")


class AuthService:
    def __init__(self, settings: Settings, db: Any):
        self.settings = settings
        self.db = db
        self._cache: TTLCache[UserContext] = TTLCache(max_items=256, ttl_seconds=60)

    def authenticate(self, authorization: str | None) -> UserContext:
        if not self.settings.auth_required:
            return LOCAL_ADMIN
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Autenticacao obrigatoria.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization.split(" ", 1)[1].strip()
        if not token:
            raise HTTPException(status_code=401, detail="Token de acesso ausente.")
        cache_key = hashlib.sha256(token.encode("utf-8")).hexdigest()
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        response = requests.get(
            f"{self.settings.supabase_url}/auth/v1/user",
            headers={
                "apikey": self.settings.supabase_publishable_key,
                "Authorization": f"Bearer {token}",
            },
            timeout=15,
        )
        if response.status_code in {401, 403}:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Sessao invalida ou expirada.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        response.raise_for_status()
        body = response.json()
        user_id = str(body.get("id") or "")
        if not user_id:
            raise HTTPException(status_code=401, detail="Usuario invalido.")
        app_metadata = body.get("app_metadata") or {}
        user_metadata = body.get("user_metadata") or {}
        username = str(
            user_metadata.get("username")
            or str(body.get("email") or "usuario").split("@", 1)[0]
        )
        role = str(app_metadata.get("role") or "member")
        profile = self.db.fetchone(
            "SELECT username, role FROM profiles WHERE id = ?", [user_id]
        )
        if profile:
            username = str(profile.get("username") or username)
            role = str(profile.get("role") or role)
        context = UserContext(id=user_id, username=username, role=role)
        self._cache.set(cache_key, context)
        return context

    @staticmethod
    def require_admin(user: UserContext) -> UserContext:
        if not user.is_admin:
            raise HTTPException(status_code=403, detail="Permissao de administrador obrigatoria.")
        return user
