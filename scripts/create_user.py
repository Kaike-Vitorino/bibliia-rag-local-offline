from __future__ import annotations

import argparse
import getpass
import os
import secrets
from pathlib import Path

import requests
from dotenv import load_dotenv


def _headers() -> dict[str, str]:
    key = os.environ.get("SUPABASE_SECRET_KEY") or os.environ.get(
        "SUPABASE_SERVICE_ROLE_KEY", ""
    )
    if not key:
        raise SystemExit("SUPABASE_SECRET_KEY is required.")
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def _find_user(base_url: str, email: str) -> dict | None:
    response = requests.get(
        f"{base_url}/auth/v1/admin/users",
        headers=_headers(),
        params={"page": 1, "per_page": 1000},
        timeout=30,
    )
    response.raise_for_status()
    for user in response.json().get("users", []):
        if str(user.get("email", "")).lower() == email.lower():
            return user
    return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Create or update a BiblioAI user.")
    parser.add_argument("username")
    parser.add_argument("--role", choices=("admin", "member"), default="member")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--password-file", type=Path)
    args = parser.parse_args()

    username = args.username.strip().lower()
    if not username or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789._-" for char in username):
        raise SystemExit("Username must use only letters, digits, dot, underscore, or dash.")
    base_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    if not base_url:
        raise SystemExit("SUPABASE_URL is required.")
    email = f"{username}@biblioai.local"
    password = secrets.token_urlsafe(24) if args.generate else getpass.getpass("Password: ")
    minimum_length = int(os.environ.get("AUTH_PASSWORD_MIN_LENGTH", "7"))
    if len(password) < minimum_length:
        raise SystemExit(f"Password must contain at least {minimum_length} characters.")

    payload = {
        "email": email,
        "password": password,
        "email_confirm": True,
        "user_metadata": {"username": username},
        "app_metadata": {"role": args.role},
    }
    existing = _find_user(base_url, email)
    if existing:
        response = requests.put(
            f"{base_url}/auth/v1/admin/users/{existing['id']}",
            headers=_headers(),
            json=payload,
            timeout=30,
        )
    else:
        response = requests.post(
            f"{base_url}/auth/v1/admin/users",
            headers=_headers(),
            json=payload,
            timeout=30,
        )
    response.raise_for_status()
    user = response.json()
    if args.password_file:
        args.password_file.parent.mkdir(parents=True, exist_ok=True)
        args.password_file.write_text(password, encoding="utf-8")
    elif args.generate:
        print(f"Temporary password (shown once): {password}")
    print(f"User ready: {username} ({user['id']}) role={args.role}")


if __name__ == "__main__":
    main()
