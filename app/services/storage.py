from __future__ import annotations

import mimetypes
from pathlib import Path
from urllib.parse import quote

import requests

from app.config import Settings


class SupabaseStorage:
    def __init__(self, settings: Settings):
        if not settings.supabase_url or not settings.supabase_secret_key:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SECRET_KEY are required in cloud mode."
            )
        self.base_url = f"{settings.supabase_url}/storage/v1"
        self.api_key = settings.supabase_secret_key
        self.bucket = settings.supabase_storage_bucket

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
        }

    def upload_path(
        self,
        local_path: Path,
        object_path: str,
        content_type: str | None = None,
        *,
        upsert: bool = True,
    ) -> str:
        mime = content_type or mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        headers = {
            **self._headers,
            "Content-Type": mime,
            "x-upsert": "true" if upsert else "false",
        }
        target = quote(object_path.strip("/"), safe="/")
        with local_path.open("rb") as handle:
            response = requests.post(
                f"{self.base_url}/object/{self.bucket}/{target}",
                headers=headers,
                data=handle,
                timeout=180,
            )
        response.raise_for_status()
        return object_path.strip("/")

    def download_to_path(self, object_path: str, target_path: Path) -> None:
        target = quote(object_path.strip("/"), safe="/")
        with requests.get(
            f"{self.base_url}/object/{self.bucket}/{target}",
            headers=self._headers,
            stream=True,
            timeout=180,
        ) as response:
            response.raise_for_status()
            with target_path.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)

    def create_signed_url(self, object_path: str, expires_in: int = 300) -> str:
        target = quote(object_path.strip("/"), safe="/")
        response = requests.post(
            f"{self.base_url}/object/sign/{self.bucket}/{target}",
            headers={**self._headers, "Content-Type": "application/json"},
            json={"expiresIn": expires_in},
            timeout=30,
        )
        response.raise_for_status()
        signed = str(response.json().get("signedURL") or "")
        if not signed:
            raise RuntimeError("Supabase Storage did not return a signed URL.")
        if signed.startswith("http"):
            return signed
        return f"{self.base_url}{signed if signed.startswith('/') else '/' + signed}"

    def create_signed_upload_url(self, object_path: str) -> str:
        target = quote(object_path.strip("/"), safe="/")
        response = requests.post(
            f"{self.base_url}/object/upload/sign/{self.bucket}/{target}",
            headers={**self._headers, "Content-Type": "application/json"},
            json={},
            timeout=30,
        )
        response.raise_for_status()
        signed = str(response.json().get("url") or "")
        if not signed:
            raise RuntimeError("Supabase Storage did not return an upload URL.")
        return signed if signed.startswith("https://") else f"{self.base_url}{signed}"

    def inspect_object(self, object_path: str) -> tuple[int, str, bytes]:
        """Validate direct uploads without downloading the complete document."""
        target = quote(object_path.strip("/"), safe="/")
        url = f"{self.base_url}/object/authenticated/{self.bucket}/{target}"
        headers = {**self._headers, "Accept-Encoding": "identity"}
        response = requests.head(url, headers=headers, timeout=30)
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", "0"))
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0]
        with requests.get(
            url,
            headers={**headers, "Range": "bytes=0-4095"},
            stream=True,
            timeout=30,
        ) as sample_response:
            sample_response.raise_for_status()
            sample = next(sample_response.iter_content(4096), b"")
        return size, content_type, sample

    def remove(self, object_path: str) -> None:
        response = requests.delete(
            f"{self.base_url}/object/{self.bucket}",
            headers={**self._headers, "Content-Type": "application/json"},
            json={"prefixes": [object_path.strip("/")]},
            timeout=30,
        )
        response.raise_for_status()

    def health(self) -> dict[str, object]:
        try:
            response = requests.get(
                f"{self.base_url}/bucket/{self.bucket}",
                headers=self._headers,
                timeout=10,
            )
            return {
                "ok": response.ok,
                "backend": "supabase-storage",
                "bucket": self.bucket,
                "private": bool(response.ok and not response.json().get("public", True)),
            }
        except requests.RequestException as exc:
            return {
                "ok": False,
                "backend": "supabase-storage",
                "error": type(exc).__name__,
            }
