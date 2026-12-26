"""Stdlib-only authentication token and secret management for Zero2YoloYard."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any, Callable, Dict, Optional

TOKEN_PREFIX = "z2y."
DEFAULT_TTL_SECONDS = 86400 * 7  # 7 days

_secret_cache: Dict[str, str] = {}
_secret_lock = threading.Lock()
_revoked_cache: Dict[str, Dict[str, Any]] = {}
_revoked_lock = threading.Lock()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def get_secret_key(storage_dir: str) -> str:
    """Return signing secret from env or persisted random key file (never hardcoded)."""
    env_secret = os.environ.get("Z2Y_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret

    abs_dir = os.path.abspath(storage_dir or ".")
    with _secret_lock:
        cached = _secret_cache.get(abs_dir)
        if cached:
            return cached

        key_path = os.path.join(abs_dir, ".secret_key")
        if os.path.isfile(key_path):
            try:
                with open(key_path, "r", encoding="utf-8") as fh:
                    stored = fh.read().strip()
                if len(stored) >= 32:
                    _secret_cache[abs_dir] = stored
                    return stored
            except OSError:
                pass

        os.makedirs(abs_dir, exist_ok=True)
        new_secret = secrets.token_hex(32)
        tmp_path = f"{key_path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(new_secret)
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, key_path)
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass
        except OSError:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        _secret_cache[abs_dir] = new_secret
        return new_secret


def _revoked_path(storage_dir: str) -> str:
    return os.path.join(os.path.abspath(storage_dir or "."), ".revoked_tokens.json")


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _load_revocation_state(storage_dir: str) -> Dict[str, Dict[str, float]]:
    abs_dir = os.path.abspath(storage_dir or ".")
    now = time.time()
    cached = _revoked_cache.get(abs_dir)
    if cached is not None:
        return {
            "tokens": {k: v for k, v in cached.get("tokens", {}).items() if v > now},
            "users": dict(cached.get("users", {})),
        }
    path = _revoked_path(abs_dir)
    tokens: Dict[str, float] = {}
    users: Dict[str, float] = {}
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                if "tokens" in raw or "users" in raw:
                    raw_tokens = raw.get("tokens") or {}
                    raw_users = raw.get("users") or {}
                    if isinstance(raw_tokens, dict):
                        tokens = {str(k): float(v) for k, v in raw_tokens.items() if isinstance(v, (int, float)) and v > now}
                    if isinstance(raw_users, dict):
                        users = {str(k): float(v) for k, v in raw_users.items() if isinstance(v, (int, float))}
                else:
                    tokens = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float)) and v > now}
        except Exception:
            tokens = {}
            users = {}
    state = {"tokens": tokens, "users": users}
    _revoked_cache[abs_dir] = state
    return {"tokens": dict(tokens), "users": dict(users)}


def _save_revocation_state(storage_dir: str, state: Dict[str, Dict[str, float]]) -> None:
    abs_dir = os.path.abspath(storage_dir or ".")
    now = time.time()
    pruned = {
        "tokens": {k: float(v) for k, v in state.get("tokens", {}).items() if v > now},
        "users": {k: float(v) for k, v in state.get("users", {}).items()},
    }
    _revoked_cache[abs_dir] = pruned
    path = _revoked_path(abs_dir)
    os.makedirs(abs_dir, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(pruned, fh)
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except OSError:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def revoke_auth_token(token: str, storage_dir: str, exp: Optional[float] = None) -> None:
    """Revoke a bearer token immediately and persist revocation until token expiry."""
    if not token or not isinstance(token, str) or not token.startswith(TOKEN_PREFIX):
        return
    if exp is None:
        exp = time.time() + DEFAULT_TTL_SECONDS
        try:
            parts = token[len(TOKEN_PREFIX):].split(".")
            if len(parts) == 2:
                payload = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get("exp"), (int, float)):
                    exp = float(payload["exp"])
        except Exception:
            pass
    digest = _token_digest(token)
    with _revoked_lock:
        state = _load_revocation_state(storage_dir)
        state["tokens"][digest] = float(exp)
        _save_revocation_state(storage_dir, state)


def revoke_all_user_tokens(username: str, storage_dir: str) -> None:
    """Revoke every bearer token previously issued to username (used by session-only logout)."""
    if not username or not isinstance(username, str):
        return
    with _revoked_lock:
        state = _load_revocation_state(storage_dir)
        prev = int(state["users"].get(username, 0))
        state["users"][username] = float(max(int(time.time() * 1000), prev + 1))
        _save_revocation_state(storage_dir, state)


def get_user_revoked_before(username: str, storage_dir: str) -> int:
    with _revoked_lock:
        state = _load_revocation_state(storage_dir)
        return int(state["users"].get(username, 0))


def is_token_revoked(token: str, storage_dir: str) -> bool:
    if not token or not isinstance(token, str):
        return True
    digest = _token_digest(token)
    with _revoked_lock:
        state = _load_revocation_state(storage_dir)
        exp = state["tokens"].get(digest)
        return bool(exp is not None and exp > time.time())


def generate_auth_token(
    user_dict: Dict[str, Any],
    storage_dir: str,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> str:
    """Build an HMAC-SHA256 signed bearer token bound to user password hash suffix and iat."""
    secret = get_secret_key(storage_dir).encode("utf-8")
    username = user_dict.get("username") or ""
    cutoff = get_user_revoked_before(username, storage_dir) if username else 0
    iat = max(int(time.time() * 1000), cutoff + 1)
    payload = {
        "jti": secrets.token_hex(12),
        "iat": iat,
        "uid": user_dict.get("user_id"),
        "u": username,
        "exp": int(time.time()) + int(ttl_seconds),
        "ph": (user_dict.get("password_hash") or "")[-12:],
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(secret, f"{TOKEN_PREFIX}{payload_b64}".encode("ascii"), hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{TOKEN_PREFIX}{payload_b64}.{sig_b64}"


def verify_auth_token(
    token: str,
    storage_dir: str,
    user_loader: Callable[[str], Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Verify signed token signature, expiry, active status, and password hash binding."""
    if not token or not isinstance(token, str):
        return None
    if not token.startswith(TOKEN_PREFIX):
        return None
    if is_token_revoked(token, storage_dir):
        return None

    body = token[len(TOKEN_PREFIX):]
    parts = body.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    if not payload_b64 or not sig_b64:
        return None

    secret = get_secret_key(storage_dir).encode("utf-8")
    expected_sig = hmac.new(secret, f"{TOKEN_PREFIX}{payload_b64}".encode("ascii"), hashlib.sha256).digest()
    expected_b64 = _b64url_encode(expected_sig)
    if not hmac.compare_digest(sig_b64, expected_b64):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp <= time.time():
        return None

    username = payload.get("u")
    if not username or not isinstance(username, str):
        return None

    revoked_before = get_user_revoked_before(username, storage_dir)
    if revoked_before > 0:
        iat = payload.get("iat")
        if not isinstance(iat, (int, float)) or int(iat) <= revoked_before:
            return None

    user = user_loader(username)
    if not user or not user.get("is_active", 1):
        return None

    expected_ph = (user.get("password_hash") or "")[-12:]
    if not hmac.compare_digest(str(payload.get("ph", "")), expected_ph):
        return None

    sanitized = dict(user)
    sanitized.pop("password_hash", None)
    return sanitized


def is_local_no_auth_enabled() -> bool:
    """Return True only when explicit desktop local no-auth override env var is enabled."""
    return os.environ.get("Z2Y_LOCAL_NO_AUTH", "").strip().lower() in ("1", "true", "yes")
