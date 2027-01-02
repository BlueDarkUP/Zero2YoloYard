"""
Zero2YoloYard (Z2YY) Agent Hub & Tool Execution Framework
==========================================================
Unified interface for autonomous AI agents to operate all computer vision
dataset, annotation, model, and video workflows programmatically.
Includes dataset distribution analysis and AI consistency review for Object Detection and Segmentation.
"""

import os
from prediction_validation import skipped_of
import sys
import json
import time
import uuid
import shutil
import logging
import urllib.request
import urllib.error
import threading
from typing import Dict, Any, List, Optional, Callable

import config
import auth_tokens
import database
import file_storage
import settings_manager
import local_model_manager
import background_tasks
import ai_models
from annotation_model import (
    AnnotationData, AnnotationObject, bbox_to_polygon, polygon_to_bbox,
    simplify_polygon, simplify_polygon_with_holes, parse_strict_expected_version
)
import dataset_health
from exporters import ExporterRegistry


# ==============================================================================
# TOOL REGISTRY & DECORATOR
# ==============================================================================

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_tool(name: str, category: str, description: str, parameters: Dict[str, Any], returns: Dict[str, Any]):
    def decorator(fn: Callable[[Dict[str, Any]], Dict[str, Any]]):
        TOOL_REGISTRY[name] = {
            "name": name,
            "category": category,
            "description": description.strip(),
            "parameters": parameters,
            "returns": returns,
            "handler": fn
        }
        return fn
    return decorator


# ==============================================================================
# AGENT MULTI-USER AUTHENTICATION & SESSION CONTEXT
# ==============================================================================

AGENT_SESSION_FILE = os.path.join(config.STORAGE_DIR, '.agent_session.json')
_CURRENT_SESSION: Optional[Dict[str, Any]] = None
_context_local = threading.local()


def get_current_invocation_context() -> Optional[Dict[str, Any]]:
    return getattr(_context_local, 'context', None)


def set_current_invocation_context(ctx: Optional[Dict[str, Any]]):
    _context_local.context = ctx


def resolve_agent_user(arguments: Optional[Dict[str, Any]] = None, context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Resolves the currently authenticated user for the agent call.
    Priority:
      1. Explicit 'auth_token' or 'token' in arguments:
         If provided, must resolve to an active user; if invalid/inactive, strictly fails (no fallback).
      2. Direct context or invocation context (e.g. from Flask request / Bearer header):
         If provided, returns active user. If context is from HTTP or has explicit_auth=True and user is None,
         strictly fails without falling back to local CLI disk session.
      3. In-memory session (_CURRENT_SESSION) if active.
      4. File-persisted session in local_storage/.agent_session.json (for local CLI continuity):
         If file is corrupted or refers to missing/inactive user, purges file and returns None.
    """
    global _CURRENT_SESSION

    # 1. Explicit argument token (must be a valid signed token)
    if arguments:
        token = arguments.get('auth_token') or arguments.get('token')
        if token:
            u = auth_tokens.verify_auth_token(
                str(token).strip(),
                config.STORAGE_DIR,
                database.get_user_with_hash_by_username,
            )
            if u and u.get('is_active', 1):
                return u
            # Explicit token was supplied but is invalid or inactive -> DO NOT fall back!
            return None

    # 2. Context provided by caller or invocation context
    active_ctx = context if context is not None else get_current_invocation_context()
    if active_ctx is not None:
        if active_ctx.get('user'):
            u = active_ctx['user']
            if u.get('is_active', 1):
                return u
            return None
        # Caller provided context indicating HTTP request or explicit auth attempt
        if active_ctx.get('from_http') or active_ctx.get('explicit_auth'):
            return None

    # 3. In-memory session
    if _CURRENT_SESSION:
        u = database.get_user_by_username(_CURRENT_SESSION.get('username', ''))
        if u and u.get('is_active', 1):
            return u
        _CURRENT_SESSION = None

    # 4. File session (CLI persistence fallback — MUST verify signed token, never trust raw username)
    if os.path.exists(AGENT_SESSION_FILE):
        try:
            with open(AGENT_SESSION_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            token = data.get('token') if isinstance(data, dict) else None
            if token:
                u = auth_tokens.verify_auth_token(
                    str(token).strip(),
                    config.STORAGE_DIR,
                    database.get_user_with_hash_by_username,
                )
                if u and u.get('is_active', 1):
                    _CURRENT_SESSION = u
                    return u
            clear_agent_session()
        except Exception as e:
            logging.debug(f"[AgentHub] Could not load persisted agent session, clearing corrupted file: {e}")
            clear_agent_session()

    # 5. Optional explicit local desktop override (off by default)
    if auth_tokens.is_local_no_auth_enabled():
        u = database.get_user_by_username('admin')
        if u and u.get('is_active', 1):
            return u

    return None


def save_agent_session(user_dict: Dict[str, Any], persist: bool = True) -> str:
    """
    Activates agent session for the given user, optionally persisting a signed token to disk for CLI continuity.
    """
    global _CURRENT_SESSION
    _CURRENT_SESSION = dict(user_dict)
    user_with_hash = database.get_user_with_hash_by_username(user_dict['username']) or user_dict
    token = auth_tokens.generate_auth_token(user_with_hash, config.STORAGE_DIR)

    if persist:
        try:
            os.makedirs(config.STORAGE_DIR, exist_ok=True)
            with open(AGENT_SESSION_FILE, 'w', encoding='utf-8') as f:
                json.dump({
                    'username': user_dict['username'],
                    'user_id': user_dict['user_id'],
                    'role': user_dict.get('role', 'annotator'),
                    'display_name': user_dict.get('display_name'),
                    'email': user_dict.get('email'),
                    'token': token,
                    'timestamp_ms': int(time.time() * 1000)
                }, f, indent=2)
            try:
                os.chmod(AGENT_SESSION_FILE, 0o600)
            except OSError:
                pass
        except Exception as e:
            logging.warning(f"[AgentHub] Failed to persist session file: {e}")

    return token


def clear_agent_session() -> None:
    """
    Clears in-memory session and removes the persistent session file.
    """
    global _CURRENT_SESSION
    _CURRENT_SESSION = None
    if os.path.exists(AGENT_SESSION_FILE):
        try:
            os.remove(AGENT_SESSION_FILE)
        except Exception as e:
            logging.warning(f"[AgentHub] Failed to remove session file: {e}")


def require_role(user: Optional[Dict[str, Any]], *allowed_roles: str) -> Dict[str, Any]:
    """
    Verifies that the resolved user is authenticated and possesses one of the allowed roles (or admin).
    """
    if not user:
        raise PermissionError("Authentication required. Please call 'z2yy_login' first or provide a valid 'auth_token'.")
    user_role = user.get('role', '')
    if user_role != 'admin' and user_role not in allowed_roles:
        raise PermissionError(f"Access denied for user '{user.get('username')}' (role: '{user_role}'). Required role: {', '.join(allowed_roles)}.")
    return user


# ==============================================================================
# BOGUS-TARGET GUARDS (no fake success / empty success for nonexistent targets)
# ==============================================================================

def _require_video(video_uuid):
    """Return the stripped uuid of an existing video or raise ValueError."""
    if not isinstance(video_uuid, str) or not video_uuid.strip():
        raise ValueError("video_uuid is required and must be a non-empty string.")
    vu = video_uuid.strip()
    if not database.get_video_entity(vu):
        raise ValueError(f"Video '{vu}' not found.")
    return vu



def _p0_annotation_type(video_uuid):
    ent = database.get_video_entity(video_uuid) or {}
    return ent.get("annotation_type") or "detection"

def _p0_reject_unsupported_ai(video_uuid, action):
    atype = _p0_annotation_type(video_uuid)
    if atype in ("polyline", "ellipse", "cuboid"):
        raise ValueError(
            f"{action} does not support '{atype}' projects: no AI model can "
            f"produce {atype} geometry, and writing a bounding box instead "
            "would silently corrupt the dataset.")
    return atype

def _optional_video(args, key="video_uuid"):
    """None when the optional scope is omitted; an explicitly supplied scope
    must name an existing video (empty string is not a silent global scope)."""
    if key not in args or args.get(key) is None:
        return None
    return _require_video(args.get(key))


def _require_frame(video_uuid, frame_number):
    if isinstance(frame_number, bool) or not isinstance(frame_number, int):
        raise ValueError("frame_number is required and must be an integer.")
    if not database.get_frame_row(video_uuid, frame_number):
        raise ValueError(f"Frame {frame_number} not found for video '{video_uuid}'.")
    return frame_number


def _require_version_info(args):
    """A no-op write (e.g. track gaps with no gap) must still carry version
    info; otherwise it is indistinguishable from a fake success."""
    exp_map = args.get("expected_versions")
    if isinstance(exp_map, dict) and exp_map:
        for v in exp_map.values():
            parse_strict_expected_version(v, required=True)
        return
    parse_strict_expected_version(args.get("expected_version"), required=True)


# ==============================================================================
# CATEGORY 0: AUTHENTICATION & MULTI-USER ACCESS
# ==============================================================================

@register_tool(
    name="z2yy_login",
    category="auth",
    description="Authenticate an AI Agent with username and password credentials. Establishes session context for subsequent CLI and API commands.",
    parameters={
        "type": "object",
        "properties": {
            "username": {"type": "string", "description": "Registered system username (e.g. admin, reviewer, annotator)."},
            "password": {"type": "string", "description": "User password."},
            "persist_session": {"type": "boolean", "description": "Whether to persist session credentials to local storage for subsequent CLI commands (default true)."}
        },
        "required": ["username", "password"]
    },
    returns={
        "type": "object",
        "properties": {
            "authenticated": {"type": "boolean"},
            "token": {"type": "string"},
            "user": {"type": "object"},
            "role": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_login(args: Dict[str, Any]) -> Dict[str, Any]:
    username = (args.get("username") or "").strip()
    password = args.get("password") or ""
    persist = bool(args.get("persist_session", True))

    user = database.authenticate_user(username, password)
    if not user:
        raise ValueError("Invalid username or password.")

    token = save_agent_session(user, persist=persist)

    try:
        from flask import has_request_context, session
        if has_request_context():
            session['user'] = user
    except Exception:
        pass

    return {
        "authenticated": True,
        "token": token,
        "user": user,
        "role": user["role"],
        "message": f"Successfully authenticated as '{username}' with role '{user['role']}'."
    }


@register_tool(
    name="z2yy_get_current_user",
    category="auth",
    description="Retrieve the active authenticated user profile, assigned role, and permissions for the current agent context.",
    parameters={
        "type": "object",
        "properties": {
            "auth_token": {"type": "string", "description": "Optional auth token or username to inspect."}
        },
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "authenticated": {"type": "boolean"},
            "user": {"type": "object"},
            "role": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_get_current_user(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    if not user:
        return {
            "authenticated": False,
            "user": None,
            "role": "anonymous",
            "message": "No active authenticated session."
        }
    return {
        "authenticated": True,
        "user": user,
        "role": user["role"],
        "message": f"Active session user: '{user['username']}' ({user['role']})."
    }


@register_tool(
    name="z2yy_logout",
    category="auth",
    description="Log out the current agent user and terminate the active local session.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "authenticated": {"type": "boolean"},
            "message": {"type": "string"}
        }
    }
)
def handle_logout(args: Dict[str, Any]) -> Dict[str, Any]:
    # Revoke any supplied, persisted, or HTTP Bearer token AND all user tokens issued before logout
    active_user = resolve_agent_user(args)
    tokens_to_revoke = []
    if args:
        t = args.get("auth_token") or args.get("token")
        if t:
            tokens_to_revoke.append(str(t).strip())
    if os.path.exists(AGENT_SESSION_FILE):
        try:
            with open(AGENT_SESSION_FILE, 'r', encoding='utf-8') as f:
                sdata = json.load(f)
            if isinstance(sdata, dict):
                if sdata.get('token'):
                    tokens_to_revoke.append(str(sdata['token']).strip())
                if not active_user and sdata.get('username'):
                    active_user = {'username': sdata['username']}
        except Exception:
            pass
    try:
        from flask import has_request_context, request, session
        if has_request_context():
            auth = request.headers.get('Authorization', '')
            if auth.startswith('Bearer '):
                tokens_to_revoke.append(auth[7:].strip())
            if not active_user and isinstance(session.get('user'), dict):
                active_user = session['user']
            session.pop('user', None)
    except Exception:
        pass
    for tok in tokens_to_revoke:
        if tok:
            auth_tokens.revoke_auth_token(tok, config.STORAGE_DIR)
    if isinstance(active_user, dict) and active_user.get('username'):
        auth_tokens.revoke_all_user_tokens(active_user['username'], config.STORAGE_DIR)
    clear_agent_session()
    return {
        "authenticated": False,
        "message": "Agent logged out successfully. Session invalidated."
    }


@register_tool(
    name="z2yy_change_password",
    category="auth",
    description="Change password for the currently authenticated user or agent session. Requires old_password verification and minimum 6-character new password.",
    parameters={
        "type": "object",
        "properties": {
            "old_password": {"type": "string", "description": "Current password of the authenticated user."},
            "new_password": {"type": "string", "description": "New password (minimum 6 characters)."},
            "confirm_password": {"type": "string", "description": "Confirmation of new password (must match new_password if provided)."},
            "auth_token": {"type": "string", "description": "Optional auth token or username for stateless execution."}
        },
        "required": ["old_password", "new_password"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "username": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_change_password(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    if not user:
        raise PermissionError("Authentication required. Please call 'z2yy_login' first or provide a valid 'auth_token'.")
    old_pw = args.get("old_password") or ""
    new_pw = args.get("new_password") or ""
    confirm_pw = args.get("confirm_password")

    if not old_pw:
        raise ValueError("Current password is required.")
    if not new_pw or not new_pw.strip() or len(new_pw) < 6:
        raise ValueError("New password must be at least 6 characters long.")
    if confirm_pw is not None and new_pw != confirm_pw:
        raise ValueError("New passwords do not match.")

    database.change_self_password(user["user_id"], old_pw, new_pw)

    return {
        "success": True,
        "username": user["username"],
        "message": f"Password changed successfully for user '{user['username']}'."
    }


@register_tool(
    name="z2yy_list_users",
    category="auth",
    description="List all registered system user accounts, roles, and status (Admin role required).",
    parameters={
        "type": "object",
        "properties": {
            "auth_token": {"type": "string", "description": "Optional admin auth token."}
        },
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "users": {"type": "array"},
            "count": {"type": "integer"}
        }
    }
)
def handle_list_users(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    require_role(user, "admin")
    users = database.list_users()
    return {
        "users": users,
        "count": len(users)
    }


@register_tool(
    name="z2yy_create_user",
    category="auth",
    description="Create a new user account with role ('admin', 'reviewer', 'annotator') (Admin role required).",
    parameters={
        "type": "object",
        "properties": {
            "username": {"type": "string", "description": "Unique username."},
            "password": {"type": "string", "description": "User password (minimum 4 characters)."},
            "role": {"type": "string", "enum": ["admin", "reviewer", "annotator"], "description": "RBAC role."},
            "display_name": {"type": "string", "description": "Display name."},
            "email": {"type": "string", "description": "Email address."},
            "auth_token": {"type": "string", "description": "Optional admin auth token."}
        },
        "required": ["username", "password", "role"]
    },
    returns={
        "type": "object",
        "properties": {
            "user_id": {"type": "integer"},
            "username": {"type": "string"},
            "role": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_create_user(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    require_role(user, "admin")
    uid = database.create_user(
        username=args["username"],
        password=args["password"],
        display_name=args.get("display_name"),
        role=args["role"],
        email=args.get("email")
    )
    return {
        "user_id": uid,
        "username": args["username"].strip(),
        "role": args["role"],
        "message": f"User '{args['username']}' created successfully with role '{args['role']}'."
    }


# ==============================================================================
# CATEGORY 1: SYSTEM & ENVIRONMENT
# ==============================================================================

@register_tool(
    name="z2yy_get_system_status",
    category="system",
    description="Retrieve system health, hardware acceleration (CUDA/CPU device, VRAM, thread count), server boot status, and environment setup completion state.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "cuda_available": {"type": "boolean"},
            "device": {"type": "string"},
            "setup_done": {"type": "boolean"},
            "threads": {"type": "integer"}
        }
    }
)
def handle_get_system_status(args: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    settings = settings_manager.load_settings()
    cuda_avail = torch.cuda.is_available()
    device_name = "cpu"
    vram_gb = 0.0
    if cuda_avail:
        try:
            device_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        except Exception:
            pass

    return {
        "status": "ONLINE",
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "vram_gb": vram_gb,
        "active_gpu_setting": settings.get("gpu_device", "auto"),
        "setup_done": bool(settings.get("initial_setup_done", False)),
        "max_workers": settings.get("max_workers", "auto"),
        "timestamp": int(time.time())
    }


@register_tool(
    name="z2yy_get_settings",
    category="system",
    description="Retrieve the complete dictionary of all 102 system configuration parameters (model thresholds, paths, mirrors, canvas defaults).",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    returns={"type": "object"}
)
def handle_get_settings(args: Dict[str, Any]) -> Dict[str, Any]:
    return {"settings": settings_manager.load_settings()}


@register_tool(
    name="z2yy_update_settings",
    category="system",
    description="Update one or more system configuration settings (e.g. gpu_device, default_preannotation_conf, download mirrors, etc.).",
    parameters={
        "type": "object",
        "properties": {
            "settings": {
                "type": "object",
                "description": "Dictionary of configuration key-value pairs to update."
            }
        },
        "required": ["settings"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "updated_keys": {"type": "array"}}}
)
def handle_update_settings(args: Dict[str, Any]) -> Dict[str, Any]:
    updates = args.get("settings", {})
    # Known-key null (emptied UI field) drops per key, rest still applies.
    updates, dropped_null = settings_manager.strip_null_known_keys(updates)
    if not updates:
        raise ValueError(
            "No valid settings keys provided"
            + (f" (dropped null key(s): {', '.join(dropped_null)})."
               if dropped_null else "."))
    err = settings_manager.validate_settings_delta(updates)
    if err:
        raise ValueError(err)
    ok, _old, _new = settings_manager.update_settings(updates)
    if not ok:
        raise ValueError("Failed to save settings.")
    if "mobilenet_model_name" in updates:
        try:
            import ai_models
            ai_models.clear_mobilenet_qc_cache()
        except Exception:
            pass
    result = {"success": True, "updated_keys": list(updates.keys())}
    if dropped_null:
        result["dropped_settings_keys"] = dropped_null
        result["warnings"] = [
            "Ignored empty (null) value(s), keeping current setting(s) "
            "for: " + ", ".join(dropped_null) + "."]
    return result

@register_tool(
    name="z2yy_reset_settings",
    category="system",
    description="Reset all system and hardware configuration settings to factory default values.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "settings": {"type": "object"}}}
)
def handle_reset_settings(args: Dict[str, Any]) -> Dict[str, Any]:
    success, current = settings_manager.reset_to_defaults()
    if success:
        try:
            import ai_models
            ai_models.clear_mobilenet_qc_cache()
        except Exception:
            pass
    return {"success": success, "settings": current}


@register_tool(
    name="z2yy_export_settings",
    category="system",
    description="Export current system settings as a portable JSON configuration dictionary.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"settings": {"type": "object"}}}
)
def handle_export_settings(args: Dict[str, Any]) -> Dict[str, Any]:
    return {"settings": settings_manager.load_settings()}


@register_tool(
    name="z2yy_import_settings",
    category="system",
    description="Import and overwrite system configuration from a provided settings dictionary.",
    parameters={
        "type": "object",
        "properties": {
            "settings": {"type": "object", "description": "Configuration dictionary to apply."}
        },
        "required": ["settings"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "settings": {"type": "object"}}}
)
def handle_import_settings(args: Dict[str, Any]) -> Dict[str, Any]:
    new_settings = args.get("settings", {})
    # Old backups migrate per key: incompatible dropped, legacy coerced.
    ok, updated, dropped, coerced, err = settings_manager.import_settings_migrated(new_settings)
    if not ok:
        raise ValueError(err)
    result = {"success": True, "settings": updated}
    warnings = []
    if dropped:
        result["dropped_settings_keys"] = dropped
        warnings.append(
            "Dropped incompatible settings key(s) from the imported "
            "backup (current values kept): " + ", ".join(dropped) + ".")
    if coerced:
        result["coerced_settings_keys"] = coerced
        warnings.append(
            "Coerced legacy settings value(s) from the imported backup "
            "for key(s): " + ", ".join(coerced) + ".")
    if warnings:
        result["warnings"] = warnings
    return result


@register_tool(
    name="z2yy_clear_cache",
    category="system",
    description="Clear cached frame features, SAM inference cache, and transient memory allocations.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "cleared_items": {"type": "integer"}}}
)
def handle_clear_cache(args: Dict[str, Any]) -> Dict[str, Any]:
    count = 0
    try:
        import ai_models
        count = ai_models.sam_tasks.frame_cache_size() if (hasattr(ai_models, "sam_tasks") and ai_models.sam_tasks) else 0
        ai_models.clear_retrieval_engine_cache()
    except Exception:
        pass
    return {"success": True, "cleared_items": count}


@register_tool(
    name="z2yy_detect_hardware",
    category="system",
    description="Query detailed system hardware telemetry: CPU cores, RAM, CUDA availability, GPU names, VRAM, and recommended compute preset.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object"}
)
def handle_detect_hardware(args: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    cpu_cores = os.cpu_count() or 4
    ram_gb = 0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        pass

    has_cuda = torch.cuda.is_available()
    gpu_devices = []
    if has_cuda:
        try:
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                dev_name = torch.cuda.get_device_name(i)
                dev_vram = round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 1)
                gpu_devices.append({
                    "id": i,
                    "name": dev_name,
                    "vram_gb": dev_vram
                })
        except Exception:
            pass

    max_vram = max([d["vram_gb"] for d in gpu_devices], default=0)
    if has_cuda and max_vram >= 12:
        recommended_preset = "desktop"
    elif has_cuda and max_vram >= 6:
        recommended_preset = "laptop"
    elif has_cuda and max_vram >= 3.5:
        recommended_preset = "portable"
    else:
        recommended_preset = "cpu"

    return {
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "has_cuda": has_cuda,
        "gpu_devices": gpu_devices,
        "recommended_preset": recommended_preset
    }



# ==============================================================================
# CATEGORY 2: FOUNDATION & CUSTOM AI MODELS
# ==============================================================================

@register_tool(
    name="z2yy_list_foundation_models",
    category="models",
    description="List all built-in foundation models (SAM 2.1 checkpoints, SAM 3, CLIP, GKDT Pose, LocateAnything, GroundingDINO) and their local installation and weight status.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    returns={"type": "object", "properties": {"models": {"type": "array"}}}
)
def handle_list_foundation_models(args: Dict[str, Any]) -> Dict[str, Any]:
    model_defs = local_model_manager.get_model_registry()
    results = []
    for m in model_defs:
        present, size_mb = local_model_manager.check_model_presence(m, base_dir=config.BASE_DIR)
        dl_status = local_model_manager.get_download_status(m["id"])
        results.append({
            "id": m["id"],
            "name": m["name"],
            "engine": m["engine"],
            "path": m["path"].replace("\\", "/"),
            "ext": m["ext"],
            "purpose": m["purpose"],
            "present": present,
            "size_mb": size_mb,
            "rare_format": m.get("rare_format", False),
            "download_status": dl_status,
        })
    return {"models": results}


@register_tool(
    name="z2yy_download_foundation_model",
    category="models",
    description="Trigger background download of a foundation model checkpoint by ID ('sam2_tiny', 'sam2_small', 'sam2_base', 'sam2_large', 'sam3_image', 'clip_b32', 'clip_b16', 'clip_l14', etc.; legacy aliases like 'sam2.1_t' and 'clip_vit_b32' are also accepted).",
    parameters={
        "type": "object",
        "properties": {
            "model_id": {
                "type": "string",
                "description": "Unique identifier of the foundation model to download."
            }
        },
        "required": ["model_id"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "message": {"type": "string"}}}
)
def handle_download_foundation_model(args: Dict[str, Any]) -> Dict[str, Any]:
    model_id = local_model_manager.resolve_model_id(args.get("model_id"))
    success, msg = local_model_manager.start_download(model_id)
    return {"success": success, "message": msg, "model_id": model_id}


@register_tool(
    name="z2yy_get_model_download_status",
    category="models",
    description="Check the download progress and status of a foundation model.",
    parameters={
        "type": "object",
        "properties": {
            "model_id": {"type": "string", "description": "Model ID to inspect."}
        },
        "required": ["model_id"]
    },
    returns={"type": "object", "properties": {"model_id": {"type": "string"}, "status": {"type": "string"}}}
)
def handle_get_model_download_status(args: Dict[str, Any]) -> Dict[str, Any]:
    model_id = local_model_manager.resolve_model_id(args.get("model_id"))
    known = {m["id"] for m in local_model_manager.get_model_registry()}
    if model_id not in known:
        raise ValueError(f"Model '{args.get('model_id')}' not found in registry.")
    status = local_model_manager.get_download_status(model_id)
    return {"model_id": model_id, "download_status": status}


@register_tool(
    name="z2yy_list_trained_models",
    category="models",
    description="List all user-trained / custom models (YOLO detection, segmentation, pose) registered in the catalog.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"models": {"type": "array"}}}
)
def handle_list_trained_models(args: Dict[str, Any]) -> Dict[str, Any]:
    models = database.get_model_list()
    return {"models": models}


@register_tool(
    name="z2yy_import_trained_model",
    category="models",
    description="Import and register a custom trained model weight file (.pt or .onnx) with description, model_type, and optional labels.",
    parameters={
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "Display name of the model."},
            "model_path": {"type": "string", "description": "Absolute path to model weight file (.pt, .onnx)."},
            "model_type": {
                "type": "string",
                "enum": ["yolo_detect", "yolo_seg", "yolo_pose"],
                "default": "yolo_detect",
                "description": "Model architecture type."
            },
            "label_filename": {"type": "string", "description": "Optional labels file path or comma-separated names."}
        },
        "required": ["description", "model_path"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "model_uuid": {"type": "string"}}}
)
def handle_import_trained_model(args: Dict[str, Any]) -> Dict[str, Any]:
    desc = args.get("description", "").strip()
    src_path = args.get("model_path", "").strip()
    model_type = args.get("model_type", "yolo_detect")
    label_filename = args.get("label_filename", "")

    if not desc or not src_path:
        raise ValueError("description and model_path are required.")
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Model file not found at path: {src_path}")

    filename = os.path.basename(src_path)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in file_storage.ALLOWED_MODEL_EXTS:
        raise ValueError(f"Unsupported model file extension: {ext!r}. Allowed: {sorted(file_storage.ALLOWED_MODEL_EXTS)}")
    if model_type not in database.ALLOWED_MODEL_TYPES:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Allowed: {sorted(database.ALLOWED_MODEL_TYPES)}")
    file_size = os.path.getsize(src_path)
    create_time = int(time.time() * 1000)

    model_uuid = database.create_model_entry(desc, filename, file_size, create_time, label_filename, model_type)
    dst_path = file_storage.get_model_path(model_uuid, ext=ext)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)

    return {"success": True, "model_uuid": model_uuid, "model_type": model_type, "path": dst_path}


@register_tool(
    name="z2yy_delete_trained_model",
    category="models",
    description="Remove a custom trained model from catalog.",
    parameters={
        "type": "object",
        "properties": {
            "model_uuid": {"type": "string", "description": "UUID of model to delete."}
        },
        "required": ["model_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_delete_trained_model(args: Dict[str, Any]) -> Dict[str, Any]:
    uuid_val = args.get("model_uuid")
    if not uuid_val or not database.get_model_entity(uuid_val):
        raise ValueError(f"Trained model '{uuid_val}' not found.")
    database.delete_model(uuid_val)
    file_storage.delete_model_files(uuid_val)
    return {"success": True, "model_uuid": uuid_val}

@register_tool(
    name="z2yy_delete_foundation_model",
    category="models",
    description="Delete downloaded weights of a foundation model to reclaim disk space.",
    parameters={
        "type": "object",
        "properties": {
            "model_id": {"type": "string", "description": "Identifier of the model to purge."}
        },
        "required": ["model_id"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "model_id": {"type": "string"}}}
)
def handle_delete_foundation_model(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    require_role(user, 'admin')

    m_id = args.get("model_id")
    registry = local_model_manager.get_model_registry()
    model_def = next((m for m in registry if m["id"] == m_id), None)
    if not model_def:
        raise ValueError(f"Foundation model not found: {m_id}")

    rel_path = (model_def.get("path") or model_def.get("dest") or "").strip()
    if not rel_path or os.path.isabs(rel_path):
        raise ValueError("Refusing to delete unsafe model path.")

    abs_base = os.path.realpath(config.BASE_DIR)
    allowed_roots = (
        os.path.realpath(os.path.join(abs_base, "checkpoints")),
        os.path.realpath(os.path.join(abs_base, "gkdt_engine")),
    )
    target = os.path.abspath(os.path.join(abs_base, rel_path))
    real_target = os.path.realpath(target)
    in_allowed_root = False
    for root in allowed_roots:
        try:
            if (os.path.commonpath([root, target]) == root and target != root and
                    os.path.commonpath([root, real_target]) == root and real_target != root):
                in_allowed_root = True
                break
        except ValueError:
            continue
    if not in_allowed_root or target == abs_base or real_target == abs_base:
        raise ValueError("Refusing to delete unsafe model path.")

    deleted = False
    if os.path.isfile(target) or os.path.islink(target):
        os.remove(target)
        deleted = True
    elif os.path.isdir(target):
        shutil.rmtree(target)
        deleted = True

    local_model_manager.DOWNLOAD_TASKS.pop(m_id, None)
    return {"success": True, "model_id": m_id, "deleted": deleted}



# ==============================================================================
# CATEGORY 3: VIDEO STREAM & ASSET INGESTION
# ==============================================================================

@register_tool(
    name="z2yy_upload_video",
    category="videos",
    description="Ingest a video file from local disk, register it in database, and queue asynchronous frame extraction at target FPS. Starting point for video annotation.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Absolute path to video file (.mp4, .avi, .mov, etc.) on local disk."},
            "description": {"type": "string", "description": "Unique title / stream identifier for this video."},
            "target_fps": {"type": "integer", "default": 5, "description": "Frame sampling rate (frames extracted per second). Default 5."},
            "annotation_type": {
                "type": "string",
                "enum": ["detection", "segmentation", "pose", "classification", "obb", "polyline", "points", "ellipse", "cuboid", "mixed"],
                "default": "detection",
                "description": "Primary annotation modality for this video stream."
            }
        },
        "required": ["file_path", "description"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "video_uuid": {"type": "string"}}}
)
def handle_upload_video(args: Dict[str, Any]) -> Dict[str, Any]:
    file_path = args.get("file_path", "").strip()
    desc = args.get("description", "").strip()
    target_fps = int(args.get("target_fps", 5))
    annotation_type = args.get("annotation_type", "detection")

    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"Video file does not exist: {file_path}")
    if not desc:
        raise ValueError("description is required.")

    existing_descs = [v['description'] for v in database.get_all_video_list()]
    if desc in existing_descs:
        desc = f"{desc}_{int(time.time())}"

    file_size = os.path.getsize(file_path)
    filename = os.path.basename(file_path)
    create_time = int(time.time() * 1000)

    video_uuid = database.create_video_entry(desc, filename, file_size, create_time, annotation_type=annotation_type)
    dst_video_path = file_storage.get_video_path(video_uuid)
    os.makedirs(os.path.dirname(dst_video_path), exist_ok=True)
    shutil.copy2(file_path, dst_video_path)

    import threading
    t = threading.Thread(
        target=background_tasks.extract_frames_task,
        args=(video_uuid, target_fps),
        name=f"AgentExtractor-{video_uuid[:6]}"
    )
    t.start()

    return {
        "success": True,
        "video_uuid": video_uuid,
        "description": desc,
        "target_fps": target_fps,
        "status": "EXTRACTING",
        "message": "Video registered and frame extraction queued in background."
    }


@register_tool(
    name="z2yy_list_videos",
    category="videos",
    description="List all registered videos, their UUIDs, descriptions, total frame count, labeled frame count, status, and annotation type.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"videos": {"type": "array"}}}
)
def handle_list_videos(args: Dict[str, Any]) -> Dict[str, Any]:
    videos = database.get_all_video_list()
    return {"videos": videos}


@register_tool(
    name="z2yy_get_video_info",
    category="videos",
    description="Get detailed metadata, total frame count, labeled frame count, resolution, and status for a specific video.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of video to inspect."}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object"}
)
def handle_get_video_info(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    entity = database.get_video_entity(v_uuid)
    if not entity:
        raise ValueError(f"Video not found: {v_uuid}")
    frames = database.get_annotated_video_frames(v_uuid)
    return {
        "video": entity,
        "annotated_frames_count": len(frames),
        "frame_dir": file_storage.get_frame_dir(v_uuid)
    }


@register_tool(
    name="z2yy_delete_video",
    category="videos",
    description="Delete a video, removing its extracted frame images, annotations, and database records.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of video to delete."}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_delete_video(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    if not v_uuid or not database.get_video_entity(v_uuid):
        raise ValueError(f"Video '{v_uuid}' not found.")
    background_tasks.active_tasks.pop(v_uuid, None)
    database.delete_video(v_uuid)
    file_storage.delete_video_files(v_uuid)
    return {"success": True, "video_uuid": v_uuid}


@register_tool(
    name="z2yy_import_frames",
    category="videos",
    description="Import a folder of pre-extracted frame images directly into a new video entry without requiring a source video file.",
    parameters={
        "type": "object",
        "properties": {
            "folder_path": {"type": "string", "description": "Directory containing image files (.jpg, .png, etc.)."},
            "description": {"type": "string", "description": "Stream title."},
            "annotation_type": {"type": "string", "default": "detection"}
        },
        "required": ["folder_path", "description"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "video_uuid": {"type": "string"}}}
)
def handle_import_frames(args: Dict[str, Any]) -> Dict[str, Any]:
    folder = args.get("folder_path")
    desc = args.get("description")
    ann_type = args.get("annotation_type", "detection")
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Directory not found: {folder}")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = sorted([f for f in os.listdir(folder) if os.path.splitext(f.lower())[1] in valid_exts])
    if not img_files:
        raise ValueError(f"No image files found in {folder}")

    create_time = int(time.time() * 1000)
    v_uuid = database.create_video_entry(desc, "imported_frames", 0, create_time, annotation_type=ann_type)
    target_dir = file_storage.get_frame_dir(v_uuid)
    os.makedirs(target_dir, exist_ok=True)

    import cv2
    width, height = 0, 0
    for idx, f in enumerate(img_files):
        src = os.path.join(folder, f)
        dst = os.path.join(target_dir, f"frame_{idx:05d}.jpg")
        ext = os.path.splitext(f)[1].lower()
        if ext in ('.jpg', '.jpeg'):
            shutil.copy2(src, dst)
            if width == 0:
                img = cv2.imread(src)
                if img is not None:
                    height, width = img.shape[:2]
        else:
            img = cv2.imread(src)
            if img is not None:
                if width == 0:
                    height, width = img.shape[:2]
                cv2.imwrite(dst, img)
            else:
                shutil.copy2(src, dst)

    database.bulk_insert_frame_rows(v_uuid, list(range(len(img_files))))
    with database.engine.begin() as conn:
        conn.execute(
            database.text("""UPDATE videos SET width = :w, height = :h, frame_count = :fc,
                             extracted_frame_count = :fc, included_frame_count = :fc, status = 'READY'
                             WHERE video_uuid = :u"""),
            {"w": width, "h": height, "fc": len(img_files), "u": v_uuid}
        )

    return {"success": True, "video_uuid": v_uuid, "imported_count": len(img_files)}

@register_tool(
    name="z2yy_get_video_frames",
    category="videos",
    description="Retrieve the sequential frame index for a video, indicating for each frame whether it has annotations, ambiguous flag, and frame number.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video."}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"frames": {"type": "array"}, "total_frames": {"type": "integer"}}}
)
def handle_get_video_frames(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _require_video(args.get("video_uuid"))
    raw_frames = database.get_video_frames(v_uuid)
    frames_meta = []
    for f in raw_frames:
        ann_json = (f.get("annotations_json") or "").strip()
        has_ann = False
        is_ambiguous = bool(f.get("is_ambiguous", False))
        if ann_json:
            try:
                ad = json.loads(ann_json)
                has_ann = bool(ad.get("objects") or ad.get("classifications"))
                is_ambiguous = bool(ad.get("is_ambiguous", is_ambiguous))
            except Exception:
                pass
        if not has_ann and (f.get("bboxes_text") or "").strip():
            has_ann = True
        frames_meta.append({
            "frame_number": f.get("frame_number"),
            "has_annotations": has_ann,
            "is_ambiguous": is_ambiguous,
            "image_url": f"/media/frames/{v_uuid}/frame_{f.get('frame_number', 0):05d}.jpg"
        })
    return {"video_uuid": v_uuid, "total_frames": len(frames_meta), "frames": frames_meta}


@register_tool(
    name="z2yy_clear_video_annotations",
    category="videos",
    description="Reset and purge all annotation data across all frames of a video.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of video whose annotations should be wiped."}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "video_uuid": {"type": "string"}}}
)
def handle_clear_video_annotations(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    if not user or user.get("role") != "admin":
        raise PermissionError("Admin privileges required to clear video annotations.")
    v_uuid = args.get("video_uuid")
    if not database.get_video_entity(v_uuid):
        raise ValueError(f"Video '{v_uuid}' not found.")
    now_ms = int(time.time() * 1000)
    username = user.get("username") or "admin"
    with database.engine.begin() as conn:
        conn.execute(
            database.text(
                "UPDATE video_frames SET bboxes_text = '', suggested_bboxes_text = '', "
                "annotations_json = '', tags = '', "
                "version = COALESCE(version, 1) + 1, updated_at_ms = :t, last_modified_by = :u "
                "WHERE video_uuid = :vu"
            ),
            {"vu": v_uuid, "t": now_ms, "u": username}
        )
        conn.execute(
            database.text("DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :vu)"),
            {"vu": v_uuid}
        )
        conn.execute(
            database.text("UPDATE videos SET labeled_frame_count = 0 WHERE video_uuid = :vu"),
            {"vu": v_uuid}
        )
    return {"success": True, "video_uuid": v_uuid, "message": "All annotations for video cleared."}



# ==============================================================================
# CATEGORY 4: CLASSES & PROMPTS
# ==============================================================================

@register_tool(
    name="z2yy_list_classes",
    category="classes",
    description="List all active annotation class labels in a project/dataset (or workspace if video_uuid is omitted).",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "Optional project/video UUID to isolate classes."}
        }
    },
    returns={"type": "object", "properties": {"labels": {"type": "array"}}}
)
def handle_list_classes(args: Dict[str, Any]) -> Dict[str, Any]:
    vu = _optional_video(args)
    labels = database.get_all_class_labels(video_uuid=vu)
    return {"labels": labels}


@register_tool(
    name="z2yy_add_class",
    category="classes",
    description="Create a new annotation class label (e.g. 'car', 'person', 'defect') scoped to a project/video_uuid.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Name of label to add."},
            "video_uuid": {"type": "string", "description": "Project/video UUID to add the class to."}
        },
        "required": ["class_name"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_add_class(args: Dict[str, Any]) -> Dict[str, Any]:
    c_name = (args.get("class_name") or args.get("label_name") or "").strip()
    vu = (args.get("video_uuid") or "").strip() or None
    if not c_name:
        raise ValueError("class_name cannot be empty.")
    if vu and not database.get_video_entity(vu):
        raise ValueError(f"Video '{vu}' not found.")
    database.add_class_label(c_name, video_uuid=vu)
    return {"success": True, "class_name": c_name, "video_uuid": vu}


@register_tool(
    name="z2yy_delete_class",
    category="classes",
    description="Delete an existing class label from the project registry.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Name of label to delete."},
            "video_uuid": {"type": "string", "description": "Project/video UUID to delete the class from."}
        },
        "required": ["class_name"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_delete_class(args: Dict[str, Any]) -> Dict[str, Any]:
    c_name = (args.get("class_name") or args.get("label_name") or "").strip()
    vu = (args.get("video_uuid") or "").strip() or None
    if not c_name:
        raise ValueError("class_name is required.")
    existing = database.get_all_class_labels(video_uuid=vu)
    if c_name not in existing:
        raise ValueError(f"Class '{c_name}' not found.")
    database.delete_class_label(c_name, video_uuid=vu)
    return {"success": True, "class_name": c_name, "video_uuid": vu}


@register_tool(
    name="z2yy_set_class_prompt",
    category="classes",
    description="Configure the SAM 3 / open-vocabulary natural language prompt for a class (e.g. class_name: 'cone', sam3_prompt: 'traffic orange cone'). Essential for zero-shot text auto-labeling.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Target class name."},
            "sam3_prompt": {"type": "string", "description": "Descriptive English phrase characterizing the object."},
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        },
        "required": ["class_name", "sam3_prompt"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_set_class_prompt(args: Dict[str, Any]) -> Dict[str, Any]:
    c_name = (args.get("class_name") or args.get("label_name") or "").strip()
    prompt = (args.get("sam3_prompt") or "").strip()
    vu = (args.get("video_uuid") or "").strip() or None
    if not c_name:
        raise ValueError("class_name is required.")
    if vu and not database.get_video_entity(vu):
        raise ValueError(f"Video '{vu}' not found.")
    existing = database.get_all_class_labels(video_uuid=vu)
    if c_name not in existing:
        raise ValueError(f"Class '{c_name}' not found.")
    database.set_class_sam3_prompt(c_name, prompt, video_uuid=vu)
    return {"success": True, "class_name": c_name, "sam3_prompt": prompt, "video_uuid": vu}


@register_tool(
    name="z2yy_list_class_prompts",
    category="classes",
    description="Retrieve class labels along with their configured open-vocab text prompts.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        }
    },
    returns={"type": "object", "properties": {"classes": {"type": "array"}}}
)
def handle_list_class_prompts(args: Dict[str, Any]) -> Dict[str, Any]:
    vu = _optional_video(args)
    prompts = database.get_all_class_labels_with_prompts(video_uuid=vu)
    normalized = [
        {"class_name": c["label_name"], "label_name": c["label_name"], "sam3_prompt": c.get("sam3_prompt")}
        for c in prompts
    ]
    return {"classes": normalized}


@register_tool(
    name="z2yy_save_pose_schema",
    category="classes",
    description="Define or update keypoint names and skeleton connections for a pose estimation class.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Target class name."},
            "keypoints": {"type": "array", "description": "List of keypoint names in order."},
            "skeleton": {"type": "array", "description": "List of 2-element index pairs connecting keypoints."},
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        },
        "required": ["class_name", "keypoints"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_save_pose_schema(args: Dict[str, Any]) -> Dict[str, Any]:
    c_name = args.get("class_name")
    vu = (args.get("video_uuid") or "").strip() or None
    kpts = args.get("keypoints", [])
    skel = args.get("skeleton", [])
    raw_dict = {
        "name": c_name,
        "keypoints": kpts,
        "points": kpts,
        "skeleton": skel,
        "edges": skel
    }
    normalized = database.normalize_pose_schema(raw_dict)
    database.set_class_keypoint_schema(c_name, normalized, video_uuid=vu)
    return {"success": True, "class_name": c_name, "schema": normalized}


@register_tool(
    name="z2yy_get_pose_schemas",
    category="classes",
    description="List registered pose keypoint schemas across classes.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        }
    },
    returns={"type": "object", "properties": {"schemas": {"type": "object"}}}
)
def handle_get_pose_schemas(args: Dict[str, Any]) -> Dict[str, Any]:
    vu = _optional_video(args)
    schemas = database.get_all_class_keypoint_schemas(video_uuid=vu)
    return {"schemas": schemas}

@register_tool(
    name="z2yy_rename_class",
    category="classes",
    description="Rename an existing annotation class label within a project (or workspace if video_uuid is omitted), updating the class registry and existing frame annotations.",
    parameters={
        "type": "object",
        "properties": {
            "old_class_name": {"type": "string", "description": "Current name of class to rename."},
            "new_class_name": {"type": "string", "description": "New target class name."},
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        },
        "required": ["old_class_name", "new_class_name"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "updated_frames_count": {"type": "integer"}}}
)
def handle_rename_class(args: Dict[str, Any]) -> Dict[str, Any]:
    user = resolve_agent_user(args)
    if not user or user.get("role") != "admin":
        raise PermissionError("Admin privileges required to rename classes.")
    username = user.get("username") or "admin"
    now_ms = int(time.time() * 1000)
    old_name = args.get("old_class_name", "").strip()
    new_name = args.get("new_class_name", "").strip()
    vu = (args.get("video_uuid") or "").strip() or None
    if not old_name or not new_name:
        raise ValueError("Both old_class_name and new_class_name are required.")
    if old_name == new_name:
        return {"success": True, "old_class_name": old_name, "new_class_name": new_name, "updated_frames_count": 0}
    if vu and not database.get_video_entity(vu):
        raise ValueError(f"Video '{vu}' not found.")

    existing_classes = database.get_all_class_labels(video_uuid=vu)
    old_in_registry = old_name in existing_classes
    updated_count = 0
    skipped_corrupt = 0
    with database.engine.begin() as conn:
        if vu:
            if new_name in existing_classes:
                conn.execute(
                    database.text("DELETE FROM class_labels WHERE label_name = :old AND video_uuid = :vu"),
                    {"old": old_name, "vu": vu}
                )
            else:
                conn.execute(
                    database.text("UPDATE class_labels SET label_name = :new WHERE label_name = :old AND video_uuid = :vu"),
                    {"old": old_name, "new": new_name, "vu": vu}
                )
            frames = conn.execute(
                database.text(
                    "SELECT vf.frame_id, vf.video_uuid, vf.annotations_json, vf.bboxes_text, "
                    "vf.tags, vf.suggested_bboxes_text, v.annotation_type "
                    "FROM video_frames vf LEFT JOIN videos v ON v.video_uuid = vf.video_uuid "
                    "WHERE vf.video_uuid = :vu AND (vf.annotations_json LIKE :pattern ESCAPE '\\' "
                    "OR vf.bboxes_text LIKE :pattern ESCAPE '\\' OR vf.tags LIKE :pattern ESCAPE '\\' "
                    "OR vf.suggested_bboxes_text LIKE :pattern ESCAPE '\\' "
                    "OR vf.frame_id IN (SELECT frame_id FROM frame_labels WHERE label_name = :old))"
                ),
                {"vu": vu, "pattern": "%" + old_name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%", "old": old_name}
            ).fetchall()
        else:
            existing_new = {
                r[0] for r in conn.execute(
                    database.text("SELECT video_uuid FROM class_labels WHERE label_name = :new"),
                    {"new": new_name}
                ).fetchall()
            }
            if existing_new:
                conn.execute(
                    database.text("DELETE FROM class_labels WHERE label_name = :old AND video_uuid IN (SELECT video_uuid FROM class_labels WHERE label_name = :new)"),
                    {"old": old_name, "new": new_name}
                )
            conn.execute(
                database.text("UPDATE class_labels SET label_name = :new WHERE label_name = :old"),
                {"old": old_name, "new": new_name}
            )
            frames = conn.execute(
                database.text(
                    "SELECT vf.frame_id, vf.video_uuid, vf.annotations_json, vf.bboxes_text, "
                    "vf.tags, vf.suggested_bboxes_text, v.annotation_type "
                    "FROM video_frames vf LEFT JOIN videos v ON v.video_uuid = vf.video_uuid "
                    "WHERE vf.annotations_json LIKE :pattern ESCAPE '\\' OR vf.bboxes_text LIKE :pattern ESCAPE '\\' "
                    "OR vf.tags LIKE :pattern ESCAPE '\\' OR vf.suggested_bboxes_text LIKE :pattern ESCAPE '\\' "
                    "OR vf.frame_id IN (SELECT frame_id FROM frame_labels WHERE label_name = :old)"
                ),
                {"pattern": "%" + old_name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%", "old": old_name}
            ).fetchall()
        for row in frames:
            fid, frame_vu, ann_raw, bt_raw, tags_raw, sbt_raw, ann_type = row
            # Normalize first: annotations_json is the truth, the text
            # columns are regenerated as projections after the rename.
            # Renaming the raw text columns directly left tags stale and
            # frame_labels pointing at labels the objects no longer had
            # (or vice versa). Corrupt frames are skipped whole.
            try:
                ann_data, _aj, _bt, _tg, _report = database.normalize_frame_payload(
                    ann_raw, bt_raw, tags_raw, ann_type)
            except database.CorruptAnnotationsError:
                skipped_corrupt += 1
                continue
            if ann_data.validate():
                skipped_corrupt += 1
                continue
            renamed = False
            for obj in ann_data.objects:
                if str(getattr(obj, 'label', '') or '').strip() == old_name:
                    obj.label = new_name
                    renamed = True
            if old_name in (ann_data.classifications or []):
                ann_data.classifications = [
                    new_name if c == old_name else c
                    for c in ann_data.classifications]
                ann_data.sanitize_classifications()
                renamed = True
            # Suggestions are not a projection; rename their label field.
            new_sbt_raw = sbt_raw
            sbt_changed = False
            if sbt_raw:
                new_lines = []
                for line in str(sbt_raw).split('\n'):
                    parts = line.split(',', 6)
                    if len(parts) >= 5 and parts[4].strip() == old_name:
                        parts[4] = new_name
                        new_lines.append(','.join(parts))
                        sbt_changed = True
                    else:
                        new_lines.append(line)
                if sbt_changed:
                    new_sbt_raw = '\n'.join(new_lines)
            canon_aj = database._canonical_annotations_json(ann_data)
            canon_bt = database._project_bboxes_text(ann_data)
            canon_tags = database._project_tags(ann_data)
            projection_changed = (
                (bt_raw or '').strip() != canon_bt.strip()
                or ((tags_raw or '').strip() not in ('', '[]')
                    and (tags_raw or '').strip() != canon_tags.strip())
                or (not (ann_raw or '').strip() and bool(canon_aj)))
            ghost_labels = conn.execute(
                database.text("SELECT COUNT(*) FROM frame_labels "
                              "WHERE frame_id = :fid AND label_name = :old"),
                {"fid": fid, "old": old_name}).scalar() or 0
            if not (renamed or sbt_changed or projection_changed or ghost_labels):
                continue
            conn.execute(
                database.text(
                    "UPDATE video_frames SET annotations_json = :ann, bboxes_text = :bt, "
                    "tags = :tg, suggested_bboxes_text = :sbt, "
                    "version = COALESCE(version, 1) + 1, "
                    "updated_at_ms = :t, last_modified_by = :u WHERE frame_id = :fid"
                ),
                {"ann": canon_aj, "bt": canon_bt, "tg": canon_tags,
                 "sbt": new_sbt_raw, "fid": fid, "t": now_ms, "u": username}
            )
            database._rebuild_frame_labels_conn(conn, fid, frame_vu, ann_data)
            updated_count += 1
    if not old_in_registry and updated_count == 0:
        raise ValueError(f"Class '{old_name}' not found.")
    res_dict = {"success": True, "old_class_name": old_name, "new_class_name": new_name, "updated_frames_count": updated_count}
    if skipped_corrupt:
        res_dict["skipped_corrupt_frames"] = skipped_corrupt
        res_dict["warning"] = (f"{skipped_corrupt} frame(s) with corrupt/invalid "
                               "annotations_json were skipped and not renamed.")
    if new_name in existing_classes:
        res_dict["merged"] = True
        merge_warning = f"Target class '{new_name}' already existed; merged '{old_name}' into '{new_name}'."
        res_dict["warning"] = (res_dict["warning"] + " " + merge_warning) \
            if res_dict.get("warning") else merge_warning
    return res_dict

@register_tool(
    name="z2yy_check_class_usage",
    category="classes",
    description="Check how many video frames use a specific class label.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Target class name."},
            "video_uuid": {"type": "string", "description": "Optional project/video UUID scope."}
        },
        "required": ["class_name"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "usage_count": {"type": "integer"}}}
)
def handle_check_class_usage(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_name = args.get("class_name")
    c_name = raw_name.strip() if isinstance(raw_name, str) else ""
    vu = _optional_video(args)
    if not c_name:
        raise ValueError("class_name is required.")
    with database.engine.connect() as _conn:
        if vu:
            _reg = {r[0] for r in _conn.execute(
                database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                {"vu": vu})}
        else:
            _reg = {r[0] for r in _conn.execute(database.text("SELECT DISTINCT label_name FROM class_labels"))}
    if c_name not in _reg:
        raise ValueError(f"Class '{c_name}' not found.")
    with database.engine.connect() as conn:
        if vu:
            count = conn.execute(
                database.text("""
                    SELECT COUNT(DISTINCT fl.frame_id)
                    FROM frame_labels fl
                    INNER JOIN video_frames vf ON fl.frame_id = vf.frame_id
                    WHERE vf.video_uuid = :vu AND fl.label_name = :ln
                """),
                {"vu": vu, "ln": c_name}
            ).scalar()
        else:
            count = conn.execute(
                database.text("SELECT COUNT(DISTINCT frame_id) FROM frame_labels WHERE label_name = :ln"),
                {"ln": c_name}
            ).scalar()
    return {"success": True, "class_name": c_name, "usage_count": count or 0}



# ==============================================================================
# CATEGORY 5: AUTONOMOUS AI ANNOTATION (ZERO-TOUCH AI)
# ==============================================================================

@register_tool(
    name="z2yy_sam3_text_predict",
    category="annotation",
    description="Perform zero-shot open-vocabulary detection & segmentation on a specific video frame using a text prompt. Returns bounding boxes, segmentation masks, and confidence scores.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video stream."},
            "frame_number": {"type": "integer", "description": "0-based index of frame to query."},
            "text_prompt": {"type": "string", "description": "Description of object to detect (e.g. 'red soda can')."},
            "confidence": {"type": "number", "default": 0.25, "description": "Detection confidence threshold."}
        },
        "required": ["video_uuid", "frame_number", "text_prompt"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "results": {"type": "array"}}}
)
def handle_sam3_text_predict(args: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics_sam_tasks import sam3_query_frame
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    prompt = args.get("text_prompt")
    conf = float(args.get("confidence", 0.25))

    results = sam3_query_frame(v_uuid, f_num, text_prompt=prompt, confidence=conf)
    return {"success": True, "video_uuid": v_uuid, "frame_number": f_num, "results": results,
            "skipped_degenerate": skipped_of(results)}


@register_tool(
    name="z2yy_sam_prompt_predict",
    category="annotation",
    description="Interactive point-guided or box-guided SAM 2 segmentation on a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "points": {"type": "array", "description": "List of [x, y] coordinates."},
            "point_labels": {"type": "array", "description": "1 for positive, 0 for negative point."},
            "box": {"type": "array", "description": "[x1, y1, x2, y2] bounding box prompt."}
        },
        "required": ["video_uuid", "frame_number"]
    },
    returns={"type": "object"}
)
def handle_sam_prompt_predict(args: Dict[str, Any]) -> Dict[str, Any]:
    import ultralytics_sam_tasks as sam_tasks
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    pts = args.get("points")
    labels = args.get("point_labels")
    box = args.get("box")

    frame_path = file_storage.ensure_frame_image(v_uuid, f_num)
    if not frame_path or not os.path.exists(frame_path):
        raise FileNotFoundError(f"Frame {f_num} not found in video {v_uuid}")

    if box and not pts:
        res = sam_tasks.sam3_query_frame(v_uuid, f_num, positive_boxes=[list(box)[:4]])
        return {"success": True, "results": res, "skipped_degenerate": skipped_of(res)}

    formatted_points = []
    if isinstance(pts, list) and pts:
        for i, p in enumerate(pts):
            lbl = int(labels[i]) if isinstance(labels, list) and i < len(labels) else 1
            if isinstance(p, dict) and "x" in p and "y" in p:
                formatted_points.append({"x": float(p["x"]), "y": float(p["y"]), "label": int(p.get("label", lbl))})
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                formatted_points.append({"x": float(p[0]), "y": float(p[1]), "label": lbl})
    res = sam_tasks.predict_box_from_point_ultralytics(frame_path, points=formatted_points or None)
    if res is None:
        return {"success": False, "error": "SAM model unavailable or failed to segment target.", "results": None}
    return {"success": True, "results": res}


@register_tool(
    name="z2yy_lam_predict",
    category="annotation",
    description="Perform LocateAnything multi-modal open-vocabulary object detection on a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "text_prompt": {"type": "string"},
            "confidence": {"type": "number", "default": 0.25},
            "point": {"type": "array", "description": "Optional [x, y] click point for point-guided LAM."}
        },
        "required": ["video_uuid", "frame_number"]
    },
    returns={"type": "object"}
)
def handle_lam_predict(args: Dict[str, Any]) -> Dict[str, Any]:
    import ai_models
    import cv2
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    text_prompt = (args.get("text_prompt") or "").strip()
    conf = float(args.get("confidence", 0.25))
    point = args.get("point")

    frame_path = file_storage.ensure_frame_image(v_uuid, f_num)
    if not frame_path or not os.path.exists(frame_path):
        raise FileNotFoundError(f"Frame {f_num} not found in video {v_uuid}")

    if text_prompt and not point:
        res = ai_models.predict_by_class_text(v_uuid, f_num, text_prompt, confidence_threshold=conf)
        return {"success": True, "results": res, "skipped_degenerate": skipped_of(res)}

    if not point or not isinstance(point, (dict, list, tuple)):
        img = cv2.imread(frame_path)
        if img is None:
            raise ValueError(f"Could not read frame {f_num} for video {v_uuid}")
        h, w = img.shape[:2]
        point_coords = [w // 2, h // 2]
    elif isinstance(point, dict) and "x" in point and "y" in point:
        point_coords = [float(point["x"]), float(point["y"])]
    elif isinstance(point, (list, tuple)) and len(point) >= 2:
        point_coords = [float(point[0]), float(point[1])]
    else:
        raise ValueError("Invalid point format; expected [x, y] or {x, y}.")

    res, err = ai_models.lam_predict(v_uuid, f_num, point_coords)
    if err:
        raise RuntimeError(err)
    return {"success": True, "results": res}


@register_tool(
    name="z2yy_pose_predict",
    category="annotation",
    description="Run GKDT pose estimation on a frame, guided by text description or bounding boxes.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "text_prompt": {"type": "string", "description": "Text prompt / class label to locate subject before pose extraction."},
            "bbox": {"type": "array", "description": "Optional [x1, y1, x2, y2] to bypass text detection."}
        },
        "required": ["video_uuid", "frame_number"]
    },
    returns={"type": "object"}
)
def handle_pose_predict(args: Dict[str, Any]) -> Dict[str, Any]:
    import gkdt_tasks
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    prompt = (args.get("text_prompt") or "").strip() or "object"
    bbox = args.get("bbox")

    frame_path = file_storage.ensure_frame_image(v_uuid, f_num)
    if not frame_path or not os.path.exists(frame_path):
        raise FileNotFoundError(f"Frame not found: {frame_path}")

    res = gkdt_tasks.predict_pose_from_text(v_uuid, f_num, class_label=prompt, bbox=bbox)
    return {"success": True, "results": res}


@register_tool(
    name="z2yy_batch_apply_class_to_videos",
    category="annotation",
    description="AUTONOMOUS MACRO: Automatically runs SAM 3 open-vocabulary detection and segmentation for a given class across entire video(s) in background. Labels all frames matching the class prompt.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Class name whose prompt will be queried."},
            "video_uuids": {"type": "array", "description": "List of video UUIDs to auto-label."},
            "confidence_threshold": {"type": "number", "default": 0.5, "description": "Detection confidence cutoff."},
            "process_all_frames": {"type": "boolean", "default": True, "description": "True to process all frames, False for unannotated only."}
        },
        "required": ["class_name", "video_uuids"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "task_uuid": {"type": "string"}}}
)
def handle_batch_apply_class_to_videos(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    from flask import current_app
    class_name = args.get("class_name")
    video_uuids = args.get("video_uuids", [])
    conf = float(args.get("confidence_threshold", 0.5))
    if not video_uuids:
        raise ValueError("video_uuids list cannot be empty.")
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            raise ValueError(f"Video '{vu}' not found.")
        _p0_reject_unsupported_ai(vu, "Batch apply")
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": vu})}
        if class_name not in _v_reg:
            raise ValueError(f"Class '{class_name}' is not registered for video '{vu}'.")
    process_all = bool(args.get("process_all_frames", True))

    if not video_uuids:
        raise ValueError("video_uuids list cannot be empty.")
    if not class_name:
        raise ValueError("class_name is required.")
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            raise ValueError(f"Video '{vu}' not found.")
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": vu})}
        if class_name not in _v_reg:
            raise ValueError(f"Class '{class_name}' is not registered for video '{vu}'.")

    task_uuid = str(uuid.uuid4())
    app_ctx = None
    try:
        app_ctx = current_app.app_context()
    except RuntimeError:
        pass

    threading.Thread(
        target=background_tasks.apply_class_to_videos_task,
        args=(task_uuid, video_uuids, class_name, conf, app_ctx, process_all),
        name=f"AgentBatchApply-{task_uuid[:8]}"
    ).start()

    return {
        "success": True,
        "task_uuid": task_uuid,
        "class_name": class_name,
        "video_uuids": video_uuids,
        "status": "RUNNING",
        "message": "Batch auto-labeling queued in background. Poll status via z2yy_get_task_status."
    }


@register_tool(
    name="z2yy_batch_apply_pose_to_videos",
    category="annotation",
    description="AUTONOMOUS MACRO: Run automated pose keypoint extraction across video(s) in background.",
    parameters={
        "type": "object",
        "properties": {
            "class_name": {"type": "string"},
            "video_uuids": {"type": "array"},
            "confidence_threshold": {"type": "number", "default": 0.5}
        },
        "required": ["class_name", "video_uuids"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "task_uuid": {"type": "string"}}}
)
def handle_batch_apply_pose_to_videos(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    from flask import current_app
    class_name = args.get("class_name")
    video_uuids = args.get("video_uuids", [])
    conf = float(args.get("confidence_threshold", 0.5))
    if not video_uuids:
        raise ValueError("video_uuids list cannot be empty.")
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            raise ValueError(f"Video '{vu}' not found.")
        _atype = _p0_annotation_type(vu)
        if _atype not in ("pose", "mixed"):
            raise ValueError(
                f"Pose batch apply requires a pose or mixed project; "
                f"video '{vu}' is '{_atype}'. Writing keypoints there would "
                "silently corrupt the dataset.")
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": vu})}
        if class_name not in _v_reg:
            raise ValueError(f"Class '{class_name}' is not registered for video '{vu}'.")

    task_uuid = str(uuid.uuid4())
    app_ctx = None
    try:
        app_ctx = current_app.app_context()
    except RuntimeError:
        pass

    threading.Thread(
        target=background_tasks.apply_pose_class_to_videos_task,
        args=(task_uuid, video_uuids, class_name, conf, app_ctx),
        name=f"AgentBatchPose-{task_uuid[:8]}"
    ).start()

    return {"success": True, "task_uuid": task_uuid, "status": "RUNNING"}


@register_tool(
    name="z2yy_pre_annotate_with_model",
    category="annotation",
    description="AUTONOMOUS MACRO: Run background pre-annotation on a video using a custom trained model (YOLO).",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "model_uuid": {"type": "string"},
            "confidence": {"type": "number", "default": 0.5},
            "merge_strategy": {"type": "string", "enum": ["skip_labeled", "overwrite"], "default": "skip_labeled", "description": "skip_labeled (default) never clears labeled frames; overwrite replaces frame annotations."}
        },
        "required": ["video_uuid", "model_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_pre_annotate_with_model(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    v_uuid = args.get("video_uuid")
    m_uuid = args.get("model_uuid")
    conf = float(args.get("confidence", 0.5))
    if not v_uuid or not database.get_video_entity(v_uuid):
        raise ValueError(f"Video '{v_uuid}' not found.")
    if not m_uuid or not database.get_model_entity(m_uuid):
        raise ValueError(f"Model '{m_uuid}' not found.")
    _p0_reject_unsupported_ai(v_uuid, "Pre-annotation")
    merge_strategy = args.get("merge_strategy") or "skip_labeled"
    if merge_strategy not in ("skip_labeled", "overwrite"):
        raise ValueError("merge_strategy must be 'skip_labeled' or 'overwrite'.")

    threading.Thread(
        target=background_tasks.pre_annotate_video_task,
        args=(v_uuid, m_uuid, {"confidence": conf, "merge_strategy": merge_strategy}),
        name=f"AgentPreAnnotate-{v_uuid[:6]}"
    ).start()

    return {"success": True, "video_uuid": v_uuid, "model_uuid": m_uuid, "status": "PRE_ANNOTATING"}

@register_tool(
    name="z2yy_find_similar_objects",
    category="annotation",
    description="Perform visual one-shot similarity search using feature embeddings on the current frame or across the dataset.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "reference_bbox": {"type": "array", "description": "[x1, y1, x2, y2] positive sample bounding box."},
            "search_scope": {"type": "string", "enum": ["frame", "dataset"], "default": "frame"},
            "use_color": {"type": "boolean", "default": False}
        },
        "required": ["video_uuid", "frame_number", "reference_bbox"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "results": {"type": "array"}}}
)
def handle_find_similar_objects(args: Dict[str, Any]) -> Dict[str, Any]:
    import ai_models
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    bbox = args.get("reference_bbox")
    scope = args.get("search_scope", "frame")
    use_col = bool(args.get("use_color", False))

    if scope == "dataset":
        raise ValueError(
            "Dataset-wide similarity search is not implemented; "
            "use search_scope='frame'.")
    res = ai_models.predict_from_one_shot(v_uuid, f_num, bbox, use_color=use_col)
    return {"success": True, "video_uuid": v_uuid, "scope": scope, "results": res}



# ==============================================================================
# CATEGORY 6: OBJECT TRACKING & TEMPORAL PROPAGATION (SAM 2)
# ==============================================================================

@register_tool(
    name="z2yy_start_tracking",
    category="tracking",
    description="Initialize SAM 2 video tracking session from a keyframe bounding box prompt.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "start_frame": {"type": "integer"},
            "bbox": {"type": "array", "description": "[x1, y1, x2, y2] bounding box to track."},
            "class_name": {"type": "string"}
        },
        "required": ["video_uuid", "start_frame", "bbox", "class_name"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "tracker_uuid": {"type": "string"}}}
)
def handle_start_tracking(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    v_uuid = args.get("video_uuid")
    start_f = int(args.get("start_frame"))
    bbox = args.get("bbox")
    c_name = args.get("class_name")
    if not v_uuid or not database.get_video_entity(v_uuid):
        raise ValueError(f"Video '{v_uuid}' not found.")

    tracker_uuid = str(uuid.uuid4())
    init_bboxes_text = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]},{c_name}"
    threading.Thread(
        target=background_tasks.start_sam2_tracking_task,
        args=(v_uuid, tracker_uuid, start_f, start_f + 50, init_bboxes_text),
        name=f"AgentTracker-{tracker_uuid[:6]}"
    ).start()

    return {"success": True, "tracker_uuid": tracker_uuid, "video_uuid": v_uuid}


@register_tool(
    name="z2yy_retrieve_tracked_bboxes",
    category="tracking",
    description="Retrieve tracked object bounding boxes across frame sequences during or after a tracking session.",
    parameters={
        "type": "object",
        "properties": {
            "tracker_uuid": {"type": "string"}
        },
        "required": ["tracker_uuid"]
    },
    returns={"type": "object", "properties": {"bboxes": {"type": "array"}}}
)
def handle_retrieve_tracked_bboxes(args: Dict[str, Any]) -> Dict[str, Any]:
    t_uuid = args.get("tracker_uuid")
    session = background_tasks.tracking_sessions.get(t_uuid)
    if not session:
        raise ValueError(f"Tracking session '{t_uuid}' not found.")
    results = session.get('results', {})
    return {"tracker_uuid": t_uuid, "session": session, "bboxes": results,
            "objects": session.get('object_results', {})}


@register_tool(
    name="z2yy_stop_tracking",
    category="tracking",
    description="Finish and terminate a tracking session, committing tracked annotations to video frames.",
    parameters={
        "type": "object",
        "properties": {
            "tracker_uuid": {"type": "string"}
        },
        "required": ["tracker_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_stop_tracking(args: Dict[str, Any]) -> Dict[str, Any]:
    t_uuid = args.get("tracker_uuid")
    session = background_tasks.tracking_sessions.get(t_uuid)
    if not session or not background_tasks.stop_tracking(t_uuid):
        raise ValueError(f"Tracking session '{t_uuid}' not found.")
    commit = None
    video_uuid = session.get('video_uuid')
    object_results = session.get('object_results') or {}
    if video_uuid and object_results:
        commit = background_tasks.save_tracking_results(video_uuid, object_results)
        if commit.get('save_failures'):
            raise ValueError(
                f"Tracking commit failed on {commit['save_failures']} frame(s); "
                f"saved {commit['objects_saved']} object(s) on "
                f"{commit['frames_saved']} frame(s).")
    return {"success": True, "tracker_uuid": t_uuid, "commit": commit}

@register_tool(
    name="z2yy_sam2_track_video",
    category="tracking",
    description="Launch SAM 2 video mask propagation tracking from start_frame to end_frame in background.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "start_frame": {"type": "integer"},
            "end_frame": {"type": "integer"},
            "init_bboxes_text": {"type": "string", "description": "Bounding box definitions on start_frame to initiate track."}
        },
        "required": ["video_uuid", "start_frame", "end_frame", "init_bboxes_text"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "tracker_uuid": {"type": "string"}}}
)
def handle_sam2_track_video(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    v_uuid = _require_video(args.get("video_uuid"))
    start_f = args.get("start_frame")
    end_f = args.get("end_frame")
    if isinstance(start_f, bool) or not isinstance(start_f, int) or isinstance(end_f, bool) or not isinstance(end_f, int):
        raise ValueError("start_frame and end_frame must be integers.")
    if start_f < 0 or end_f < start_f:
        raise ValueError("Invalid frame segment: require 0 <= start_frame <= end_frame.")
    _require_frame(v_uuid, start_f)
    _require_frame(v_uuid, end_f)
    bboxes_text = args.get("init_bboxes_text")
    if not isinstance(bboxes_text, str) or not bboxes_text.strip():
        raise ValueError("init_bboxes_text is required.")

    tracker_uuid = str(uuid.uuid4())
    threading.Thread(
        target=background_tasks.start_sam2_batch_tracking_task,
        args=(v_uuid, tracker_uuid, start_f, end_f, bboxes_text),
        name=f"AgentSAM2Tracker-{tracker_uuid[:6]}"
    ).start()
    return {"success": True, "tracker_uuid": tracker_uuid, "video_uuid": v_uuid}



# ==============================================================================
# CATEGORY 7: FRAME ANNOTATIONS & INTERPOLATION
# ==============================================================================

@register_tool(
    name="z2yy_get_frame_annotations",
    category="annotations",
    description="Retrieve all annotations (bounding boxes, polygons, keypoints) on a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"}
        },
        "required": ["video_uuid", "frame_number"]
    },
    returns={"type": "object", "properties": {"annotations": {"type": "object"}}}
)
def handle_get_frame_annotations(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _require_video(args.get("video_uuid"))
    f_num = _require_frame(v_uuid, args.get("frame_number"))
    data = database.get_frame_annotations(v_uuid, f_num)
    return {"video_uuid": v_uuid, "frame_number": f_num, "annotations": data or {"objects": []}}


def _resolve_agent_expected_version(args: Dict[str, Any], video_uuid: str, frame_number: int) -> int:
    """Resolve and strictly validate expected_version for agent write tools."""
    exp_map = args.get("expected_versions")
    if isinstance(exp_map, dict):
        key_pair = f"{video_uuid}:{frame_number}"
        if key_pair in exp_map:
            return parse_strict_expected_version(exp_map[key_pair], required=True)
        if str(frame_number) in exp_map:
            return parse_strict_expected_version(exp_map[str(frame_number)], required=True)
    return parse_strict_expected_version(args.get("expected_version"), required=True)


def _warning_fields(res):
    """Pick warning fields out of a database result so class
    auto-registration / blocked registration is never silent."""
    if not isinstance(res, dict):
        return {}
    return {k: res[k] for k in ('warnings', 'newly_registered_classes', 'skipped_unregistered_classes') if res.get(k)}


def _save_frame_checked(v_uuid, f_num, ann_json, expected_version=None, user="agent", auto_register_classes=False):
    """Save frame annotations with strict optimistic locking and raise on missing version/failure/not-found/conflict."""
    exp_ver = parse_strict_expected_version(expected_version, required=True)
    res = database.save_frame_annotations(
        v_uuid, f_num, ann_json,
        expected_version=exp_ver,
        user=user,
        auto_register_classes=auto_register_classes,
    )
    if not isinstance(res, dict) or not res.get("success", False):
        msg = (res or {}).get("message") if isinstance(res, dict) else "Failed to save frame annotations."
        raise ValueError(msg or "Failed to save frame annotations.")
    return res


@register_tool(
    name="z2yy_save_frame_annotations",
    category="annotations",
    description="Save or overwrite annotations on a specific video frame with structured objects (bboxes, labels, polygons, keypoints) and optimistic concurrency control.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "annotations": {
                "type": "object",
                "description": "AnnotationData dictionary containing 'objects' list."
            },
            "expected_version": {
                "type": "integer",
                "description": "Optimistic concurrency version tag (required unless force=True as admin)."
            },
            "force": {
                "type": "boolean",
                "description": "Force overwrite regardless of version conflict (default false)."
            }
        },
        "required": ["video_uuid", "frame_number", "annotations", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "version": {"type": "integer"}}}
)
def handle_save_frame_annotations(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    ann_dict = args.get("annotations", {})
    expected_version = args.get("expected_version")
    force_raw = args.get("force", False)
    if not isinstance(force_raw, bool):
        raise ValueError("Invalid force: must be a boolean.")
    force = force_raw

    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"

    if force:
        if not user or user.get("role") != "admin":
            raise PermissionError("Admin privileges required for force overwrite.")
    else:
        expected_version = parse_strict_expected_version(expected_version, required=True)

    is_admin = bool(user and user.get("role") == "admin")
    ann_json = json.dumps(ann_dict) if isinstance(ann_dict, dict) else str(ann_dict)
    res = database.save_frame_annotations(
        v_uuid, f_num, ann_json,
        expected_version=None if force else expected_version,
        user=username,
        auto_register_classes=is_admin,
    )
    if not isinstance(res, dict) or not res.get("success", False):
        raise ValueError((res or {}).get("message") or "Failed to save frame annotations.")

    return {
        "success": True,
        "video_uuid": v_uuid,
        "frame_number": f_num,
        "version": res.get("version", 1) if isinstance(res, dict) else 1,
        "last_modified_by": username,
        **_warning_fields(res),
    }


@register_tool(
    name="z2yy_interpolate_bboxes",
    category="annotations",
    description="Linearly interpolate an object between two keyframes across intermediate frames. Plain start/end bboxes interpolate as boxes; pass start_object/end_object (full annotation objects) to preserve polygon/obb/ellipse/cuboid/keypoint geometry. Degradations are returned in warnings.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "start_frame": {"type": "integer"},
            "end_frame": {"type": "integer"},
            "start_bbox": {"type": "array", "description": "[x1, y1, x2, y2]"},
            "end_bbox": {"type": "array", "description": "[x1, y1, x2, y2]"},
            "start_object": {"type": "object", "description": "Optional full start annotation object (overrides start_bbox geometry)."},
            "end_object": {"type": "object", "description": "Optional full end annotation object (overrides end_bbox geometry)."},
            "object_id": {"type": "string", "description": "Optional stable object/track ID reused on every interpolated frame."},
            "class_name": {"type": "string"},
            "end_class_name": {"type": "string", "description": "Optional end keyframe label when it differs from class_name."},
            "expected_version": {"type": "integer", "description": "Optimistic concurrency version required for intermediate frames."},
            "expected_versions": {"type": "object", "description": "Optional per-frame expected_version map keyed by frame number."}
        },
        "required": ["video_uuid", "start_frame", "end_frame", "class_name", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "interpolated_frames": {"type": "integer"}, "object_id": {"type": "string"}, "warnings": {"type": "array"}}}
)
def handle_interpolate_bboxes(args: Dict[str, Any]) -> Dict[str, Any]:
    from interpolation import (
        aggregate_warnings, coerce_object_dict, interpolate_object,
        merge_response_warnings, MAX_TRACK_GAP, MAX_MANUAL_GAP,
    )
    v_uuid = args.get("video_uuid")
    sf = int(args.get("start_frame"))
    ef = int(args.get("end_frame"))
    cls = args.get("class_name")
    if ef <= sf:
        raise ValueError("end_frame must be greater than start_frame")
    if not str(cls or "").strip():
        raise ValueError("class_name is required.")

    object_id = str(args.get("object_id") or uuid.uuid4())

    def _endpoint(raw_object, raw_bbox, label):
        if isinstance(raw_object, dict):
            obj = coerce_object_dict(raw_object, default_id=object_id,
                                     default_label=label or "")
            if obj is not None and (obj.get("bbox") or obj.get("points")
                                    or obj.get("polygon")
                                    or obj.get("keypoints")
                                    or obj.get("ellipse")
                                    or obj.get("cuboid") or obj.get("obb")
                                    or obj.get("type") in ("mask", "tag")):
                return obj
            raise ValueError("start_object/end_object must carry geometry.")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(
                "start_bbox/end_bbox must be [x1, y1, x2, y2] arrays "
                "(or pass start_object/end_object).")
        coords = []
        for value in raw_bbox:
            if isinstance(value, bool):
                raise ValueError("bbox coordinates must be finite numbers.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError("bbox coordinates must be finite numbers.")
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError("bbox coordinates must be finite numbers.")
            coords.append(number)
        return {"id": object_id, "type": "bbox", "label": label,
                "bbox": coords}

    start_obj = _endpoint(args.get("start_object"), args.get("start_bbox"), cls)
    end_obj = _endpoint(args.get("end_object"), args.get("end_bbox"),
                        args.get("end_class_name") or cls)

    warnings = []
    total_frames = ef - sf
    if total_frames > MAX_MANUAL_GAP:
        raise ValueError(
            f"Interpolation gap of {total_frames} frames exceeds the "
            f"manual limit of {MAX_MANUAL_GAP} frames; split the range.")
    if total_frames > MAX_TRACK_GAP:
        warnings.append(
            f"Object {object_id}: keyframe gap is {total_frames} frames "
            f"(track-gap limit {MAX_TRACK_GAP}); interpolating anyway "
            "because the range was requested explicitly.")

    # Project guard: plain-box interpolation writes bbox objects, so it
    # is only honest in detection/mixed projects.  Full-object payloads
    # keep their richer shape through the shared core and stay allowed.
    if start_obj.get("type") == "bbox" and end_obj.get("type") == "bbox":
        _atype = _p0_annotation_type(v_uuid)
        if _atype not in ("detection", "mixed"):
            raise ValueError(
                f"Bbox interpolation requires a detection or mixed project; "
                f"this project is '{_atype}'. Use track-gap interpolation so "
                "shape type is preserved.")

    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"
    updates = []
    for i in range(1, total_frames):
        alpha = i / total_frames
        curr_f = sf + i
        exp_ver = _resolve_agent_expected_version(args, v_uuid, curr_f)
        result, step_warnings = interpolate_object(start_obj, end_obj, alpha)
        warnings.extend(step_warnings)
        if result is None:
            continue
        result["id"] = object_id
        new_obj = AnnotationObject.from_dict(result)

        def _mut_bbox(curr_ann, _new_obj=new_obj, _oid=object_id):
            curr_ann.objects = [o for o in curr_ann.objects if o.id != _oid]
            curr_ann.objects.append(_new_obj)
            return curr_ann

        updates.append((v_uuid, curr_f, exp_ver, _mut_bbox))

    is_admin = bool(user and user.get("role") == "admin")
    batch_res = {}
    if updates:
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get("success"):
            raise ValueError(batch_res.get("message") or "Interpolation failed.")
        interpolated = batch_res.get("updated_count", 0)
    else:
        _require_version_info(args)
        interpolated = 0

    response = {"success": True, "interpolated_frames": interpolated,
                "object_id": object_id, **_warning_fields(batch_res)}
    return merge_response_warnings(response, aggregate_warnings(warnings))


@register_tool(
    name="z2yy_interpolate_pose_keypoints",
    category="annotations",
    description="Smoothly interpolate skeleton keypoint positions between two keyframes across intermediate frames. Keypoints are matched by name; keypoints present on only one keyframe grow/shrink from the pose centroid instead of being dropped. Degradations are returned in warnings.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "start_frame": {"type": "integer"},
            "end_frame": {"type": "integer"},
            "start_keypoints": {"type": "array"},
            "end_keypoints": {"type": "array"},
            "start_object": {"type": "object", "description": "Optional full start keypoint object (overrides start_keypoints, preserves metadata)."},
            "end_object": {"type": "object", "description": "Optional full end keypoint object (overrides end_keypoints, preserves metadata)."},
            "object_id": {"type": "string", "description": "Optional stable object/track ID reused on every interpolated frame."},
            "class_name": {"type": "string"},
            "end_class_name": {"type": "string", "description": "Optional end keyframe label when it differs from class_name."},
            "expected_version": {"type": "integer", "description": "Optimistic concurrency version required for intermediate frames."},
            "expected_versions": {"type": "object", "description": "Optional per-frame expected_version map keyed by frame number."}
        },
        "required": ["video_uuid", "start_frame", "end_frame", "class_name", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "interpolated_frames": {"type": "integer"}, "object_id": {"type": "string"}, "warnings": {"type": "array"}}}
)
def handle_interpolate_pose_keypoints(args: Dict[str, Any]) -> Dict[str, Any]:
    from interpolation import (
        aggregate_warnings, coerce_object_dict, interpolate_object,
        merge_response_warnings, MAX_TRACK_GAP, MAX_MANUAL_GAP,
    )
    v_uuid = args.get("video_uuid")
    sf = int(args.get("start_frame"))
    ef = int(args.get("end_frame"))
    cls = args.get("class_name")
    if ef <= sf:
        raise ValueError("end_frame must be greater than start_frame.")
    if not str(cls or "").strip():
        raise ValueError("class_name is required.")

    object_id = str(args.get("object_id") or uuid.uuid4())

    def _endpoint(raw_object, raw_keypoints, label):
        if isinstance(raw_object, dict):
            obj = coerce_object_dict(raw_object, default_id=object_id,
                                     default_label=label or "")
            if obj is not None and obj.get("keypoints"):
                obj.setdefault("type", "keypoint")
                return obj
            raise ValueError(
                "start_object/end_object must carry keypoints.")
        if not isinstance(raw_keypoints, (list, tuple)) or not raw_keypoints:
            raise ValueError(
                "start_keypoints/end_keypoints must be non-empty arrays "
                "(or pass start_object/end_object).")
        keypoints = []
        for index, kp in enumerate(raw_keypoints):
            if not isinstance(kp, dict):
                raise ValueError("Each keypoint must be an object with x/y.")
            coords = []
            for axis in ("x", "y"):
                value = kp.get(axis)
                if isinstance(value, bool):
                    raise ValueError("Keypoint coordinates must be finite numbers.")
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise ValueError("Keypoint coordinates must be finite numbers.")
                if number != number or number in (float("inf"), float("-inf")):
                    raise ValueError("Keypoint coordinates must be finite numbers.")
                coords.append(number)
            entry = dict(kp)
            entry.setdefault("name", f"pt_{index}")
            entry["x"], entry["y"] = coords
            entry.setdefault("v", 2)
            keypoints.append(entry)
        return {"id": object_id, "type": "keypoint", "label": label,
                "keypoints": keypoints}

    start_obj = _endpoint(args.get("start_object"),
                          args.get("start_keypoints"), cls)
    end_obj = _endpoint(args.get("end_object"), args.get("end_keypoints"),
                        args.get("end_class_name") or cls)

    warnings = []
    total = ef - sf
    if total > MAX_MANUAL_GAP:
        raise ValueError(
            f"Pose interpolation gap of {total} frames exceeds the "
            f"manual limit of {MAX_MANUAL_GAP} frames; split the range.")
    if total > MAX_TRACK_GAP:
        warnings.append(
            f"Object {object_id}: keyframe gap is {total} frames "
            f"(track-gap limit {MAX_TRACK_GAP}); interpolating anyway "
            "because the range was requested explicitly.")

    _atype = _p0_annotation_type(v_uuid)
    if _atype not in ("pose", "mixed"):
        raise ValueError(
            f"Pose interpolation requires a pose or mixed project; "
            f"this project is '{_atype}'.")

    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"
    updates = []
    for i in range(1, total):
        alpha = i / total
        curr_f = sf + i
        exp_ver = _resolve_agent_expected_version(args, v_uuid, curr_f)
        result, step_warnings = interpolate_object(start_obj, end_obj, alpha)
        warnings.extend(step_warnings)
        if result is None:
            continue
        result["id"] = object_id
        new_obj = AnnotationObject.from_dict(result)

        def _mut_kp(curr_ann, _new_obj=new_obj, _oid=object_id):
            curr_ann.objects = [o for o in curr_ann.objects if o.id != _oid]
            curr_ann.objects.append(_new_obj)
            return curr_ann

        updates.append((v_uuid, curr_f, exp_ver, _mut_kp))

    is_admin = bool(user and user.get("role") == "admin")
    batch_res = {}
    if updates:
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get("success"):
            raise ValueError(batch_res.get("message") or "Pose interpolation failed.")
        interpolated = batch_res.get("updated_count", 0)
    else:
        _require_version_info(args)
        interpolated = 0

    response = {"success": True, "interpolated_frames": interpolated,
                "object_id": object_id, **_warning_fields(batch_res)}
    return merge_response_warnings(response, aggregate_warnings(warnings))


@register_tool(
    name="z2yy_interpolate_track_gaps",
    category="annotations",
    description="Batch interpolate object track positions across intermediate unannotated frames between keyframes, preserving each track's shape type (polygon/obb/ellipse/cuboid/keypoint/...) via the shared interpolation core. Parse failures, over-long gaps, mask/tag skips and degradations are returned in warnings.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video stream."},
            "object_id": {"type": "string", "description": "Optional object/track ID to interpolate. If omitted, interpolates all tracks."},
            "start_frame": {"type": "integer", "description": "Optional starting frame boundary."},
            "end_frame": {"type": "integer", "description": "Optional ending frame boundary."},
            "expected_version": {"type": "integer", "description": "Optimistic concurrency version required for intermediate frames."},
            "expected_versions": {"type": "object", "description": "Optional per-frame expected_version map keyed by frame number."}
        },
        "required": ["video_uuid", "expected_version"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "interpolated_frames_count": {"type": "integer"},
            "tracks_count": {"type": "integer"},
            "message": {"type": "string"},
            "warnings": {"type": "array"}
        }
    }
)
def handle_interpolate_track_gaps(args: Dict[str, Any]) -> Dict[str, Any]:
    from interpolation import merge_response_warnings, plan_track_gap_updates
    video_uuid = _require_video(args.get("video_uuid"))
    object_id = args.get("object_id")
    start_frame = args.get("start_frame")
    end_frame = args.get("end_frame")

    frames = database.get_video_frames(video_uuid)
    if not frames:
        raise ValueError(f"No frames found for video '{video_uuid}'.")

    if start_frame is not None or end_frame is not None:
        if isinstance(start_frame, bool) or isinstance(end_frame, bool):
            raise ValueError("start_frame/end_frame must be integers.")
        min_f = int(start_frame) if start_frame is not None else 0
        max_f = int(end_frame) if end_frame is not None else 999999999
        frames = [f for f in frames if min_f <= f['frame_number'] <= max_f]

    plan = plan_track_gap_updates(frames, object_id=object_id)
    if object_id and not plan['found']:
        raise ValueError(f"Track object_id '{object_id}' not found in video frames.")

    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"
    updates = []
    version_cache = {}
    for curr_fn, oid, result in plan['planned']:
        if curr_fn not in version_cache:
            version_cache[curr_fn] = _resolve_agent_expected_version(
                args, video_uuid, curr_fn)
        new_obj = AnnotationObject.from_dict(result)

        def _mut_tg(curr_data, _oid=oid, _new_obj=new_obj):
            curr_data.objects = [o for o in curr_data.objects if o.id != _oid]
            curr_data.objects.append(_new_obj)
            return curr_data

        updates.append((video_uuid, curr_fn, version_cache[curr_fn], _mut_tg))

    is_admin = bool(user and user.get("role") == "admin")
    batch_res = {}
    if updates:
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get("success"):
            raise ValueError(batch_res.get("message") or "Track gap interpolation failed.")
        total_interpolated = batch_res.get("updated_count", 0)
        tracks_interpolated = len(plan['tracks_touched'])
    else:
        _require_version_info(args)
        total_interpolated = 0
        tracks_interpolated = 0

    skipped_tracks = plan.get('skipped_gaps', 0)
    response = {
        "success": True,
        "interpolated_frames_count": total_interpolated,
        "tracks_count": tracks_interpolated,
        "skipped_tracks": skipped_tracks,
        "message": (f"Interpolated {total_interpolated} frames across "
                    f"{tracks_interpolated} tracks; {skipped_tracks} "
                    "gap(s) skipped (unsupported/type mismatch)."),
        **_warning_fields(batch_res),
    }
    return merge_response_warnings(response, plan['warnings'])


@register_tool(
    name="z2yy_simplify_polygon",
    category="annotations",
    description="Douglas-Peucker polygon vertex reduction algorithm to optimize high-density polygon annotations while preserving geometric shape.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video stream."},
            "frame_number": {"type": "integer", "description": "Frame number containing the polygon."},
            "object_id": {"type": "string", "description": "Object ID of the polygon annotation."},
            "tolerance": {"type": "number", "description": "Epsilon simplification tolerance in pixels (default: 2.0).", "default": 2.0},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "object_id", "expected_version"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "original_points_count": {"type": "integer"},
            "simplified_points_count": {"type": "integer"},
            "reduction_percent": {"type": "number"}
        }
    }
)
def handle_simplify_polygon(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    fn = int(args.get("frame_number"))
    oid = args.get("object_id")
    tol = float(args.get("tolerance", 2.0))
    exp_ver = parse_strict_expected_version(args.get("expected_version"), required=True)
    _atype = _p0_annotation_type(v_uuid)
    if _atype not in ("detection", "segmentation", "mixed"):
        raise ValueError(
            f"Shape conversion requires a detection, segmentation or mixed "
            f"project; this project is '{_atype}'.")
    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"

    ann_dict = database.get_frame_annotations(v_uuid, fn)
    if not ann_dict:
        raise ValueError(f"No annotations found for frame {fn} of video '{v_uuid}'.")

    ann_data = AnnotationData.from_dict(ann_dict)
    target = next((o for o in ann_data.objects if o.id == oid), None)
    if not target:
        raise ValueError(f"Object '{oid}' not found in frame {fn}.")

    if target.type != 'polygon' or not target.points:
        raise ValueError(f"Object '{oid}' is not a polygon annotation.")

    orig_len = len(target.points)
    simplified, simplified_holes = simplify_polygon_with_holes(target.points, getattr(target, 'holes', None), tolerance=tol)
    target.points = simplified
    target.polygon = simplified
    target.holes = simplified_holes
    save_res = _save_frame_checked(v_uuid, fn, ann_data.to_json(), expected_version=exp_ver, user=username)

    return {
        "success": True,
        **_warning_fields(save_res),
        "original_points_count": orig_len,
        "simplified_points_count": len(simplified),
        "reduction_percent": round((1.0 - len(simplified) / max(1, orig_len)) * 100.0, 1),
        "object_id": oid
    }


@register_tool(
    name="z2yy_convert_annotation_shape",
    category="annotations",
    description="Convert between Bounding Box ('bbox') and Polygon ('polygon') geometric representations for an annotation object.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video stream."},
            "frame_number": {"type": "integer", "description": "Frame number containing the object."},
            "object_id": {"type": "string", "description": "Object ID to convert."},
            "target_shape": {"type": "string", "enum": ["bbox", "polygon"], "description": "Target shape type ('bbox' or 'polygon')."},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "object_id", "target_shape", "expected_version"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "object_id": {"type": "string"},
            "new_shape": {"type": "string"}
        }
    }
)
def handle_convert_annotation_shape(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    fn = int(args.get("frame_number"))
    oid = args.get("object_id")
    target_shape = args.get("target_shape")
    exp_ver = parse_strict_expected_version(args.get("expected_version"), required=True)
    user = resolve_agent_user(args)
    username = user["username"] if user else "agent"

    ann_dict = database.get_frame_annotations(v_uuid, fn)
    if not ann_dict:
        raise ValueError(f"No annotations found for frame {fn} of video '{v_uuid}'.")

    ann_data = AnnotationData.from_dict(ann_dict)
    target = next((o for o in ann_data.objects if o.id == oid), None)
    if not target:
        raise ValueError(f"Object '{oid}' not found in frame {fn}.")

    if target_shape == 'polygon':
        if target.type == 'bbox' and target.bbox:
            poly = bbox_to_polygon(target.bbox)
            target.type = 'polygon'
            target.points = poly
            target.polygon = poly
            target.bbox = None
            target.holes = []
            target.obb = None
            target.ellipse = None
            target.cuboid = None
            target.keypoints = None
        else:
            raise ValueError(f"Object '{oid}' is already a polygon or lacks bounding box coordinates.")
    elif target_shape == 'bbox':
        if target.type == 'polygon' and target.points:
            b = polygon_to_bbox(target.points)
            if not b:
                raise ValueError("Could not calculate bounding box from polygon points.")
            target.type = 'bbox'
            target.bbox = b
            target.points = None
            target.polygon = None
            target.holes = []
            target.obb = None
            target.ellipse = None
            target.cuboid = None
            target.keypoints = None
        else:
            raise ValueError(f"Object '{oid}' is already a bbox or lacks polygon points.")
    else:
        raise ValueError("target_shape must be 'bbox' or 'polygon'.")

    save_res = _save_frame_checked(v_uuid, fn, ann_data.to_json(), expected_version=exp_ver, user=username)

    return {
        "success": True,
        "object_id": oid,
        "new_shape": target_shape,
        **_warning_fields(save_res)
    }


@register_tool(
    name="z2yy_add_annotation_object",
    category="annotations",
    description="Add or update a single annotation object (bounding box, segmentation polygon, or pose keypoint skeleton) on a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "UUID of the video stream."},
            "frame_number": {"type": "integer", "description": "Target frame number."},
            "type": {"type": "string", "enum": ["bbox", "polygon", "keypoint"], "default": "bbox"},
            "label": {"type": "string", "description": "Class name for this object."},
            "bbox": {"type": "array", "description": "[x1, y1, x2, y2] bounding box coordinates."},
            "points": {"type": "array", "description": "[[x, y], ...] polygon vertex coordinates for segmentation."},
            "holes": {"type": "array", "description": "[[[x, y], ...], ...] interior hole polygon coordinates for segmentation."},
            "keypoints": {"type": "array", "description": "[{'name': '...', 'x': x, 'y': y, 'v': v}, ...] keypoint list for pose estimation."},
            "object_id": {"type": "string", "description": "Optional custom unique identifier for this object."},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "label", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "object_id": {"type": "string"}}}
)
def handle_add_annotation_object(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    obj_type = args.get("type", "bbox")
    label = args.get("label")
    bbox = args.get("bbox")
    points = args.get("points")
    holes = args.get("holes")
    keypoints = args.get("keypoints")
    if bbox is None and points is None and keypoints is None:
        raise ValueError("At least one geometry field (bbox, points, or keypoints) is required.")
    obj_id = args.get("object_id") or f"{obj_type}_{int(time.time()*1000)}_{uuid.uuid4().hex[:4]}"

    ann_dict = database.get_frame_annotations(v_uuid, f_num) or {"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}
    objs = ann_dict.setdefault("objects", [])
    
    existing_idx = next((i for i, o in enumerate(objs) if o.get("id") == obj_id), None)
    new_obj = {
        "id": obj_id,
        "type": obj_type,
        "label": label,
        "bbox": bbox,
        "points": points,
        "keypoints": keypoints
    }
    if holes:
        new_obj["holes"] = holes
    if existing_idx is not None:
        objs[existing_idx] = new_obj
    else:
        objs.append(new_obj)

    user = resolve_agent_user(args)
    is_admin = bool(user and user.get("role") == "admin")
    username = user["username"] if user else "agent"
    save_res = _save_frame_checked(v_uuid, f_num, json.dumps(ann_dict), expected_version=args.get("expected_version"), user=username, auto_register_classes=is_admin)
    return {"success": True, "object_id": obj_id, "video_uuid": v_uuid, "frame_number": f_num, **_warning_fields(save_res)}


@register_tool(
    name="z2yy_delete_annotation_object",
    category="annotations",
    description="Remove a specific annotation object by its ID from a video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "object_id": {"type": "string", "description": "ID of the object to delete."},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "object_id", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_delete_annotation_object(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    obj_id = args.get("object_id")
    exp_ver = parse_strict_expected_version(args.get("expected_version"), required=True)

    if not database.get_frame_row(v_uuid, f_num):
        raise ValueError(f"Frame {f_num} of video '{v_uuid}' not found.")

    ann_dict = database.get_frame_annotations(v_uuid, f_num)
    if not ann_dict or "objects" not in ann_dict:
        raise ValueError(f"Object '{obj_id}' not found in frame {f_num}.")

    initial_len = len(ann_dict["objects"])
    ann_dict["objects"] = [o for o in ann_dict["objects"] if o.get("id") != obj_id]
    deleted = len(ann_dict["objects"]) < initial_len
    if not deleted:
        raise ValueError(f"Object '{obj_id}' not found in frame {f_num}.")
    save_res = _save_frame_checked(v_uuid, f_num, json.dumps(ann_dict), expected_version=exp_ver)
    return {"success": True, "deleted": True, "object_id": obj_id, **_warning_fields(save_res)}


@register_tool(
    name="z2yy_clear_frame_annotations",
    category="annotations",
    description="Clear all annotation objects and classification tags on a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_clear_frame_annotations(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    empty_ann = {"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}
    _save_frame_checked(v_uuid, f_num, json.dumps(empty_ann), expected_version=args.get("expected_version"))
    return {"success": True, "video_uuid": v_uuid, "frame_number": f_num}


@register_tool(
    name="z2yy_set_frame_ambiguous",
    category="annotations",
    description="Flag or unflag a video frame as ambiguous (requiring human review or disambiguation).",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "is_ambiguous": {"type": "boolean", "default": True},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "is_ambiguous": {"type": "boolean"}}}
)
def handle_set_frame_ambiguous(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    is_amb = bool(args.get("is_ambiguous", True))

    ann_dict = database.get_frame_annotations(v_uuid, f_num) or {"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}
    ann_dict["is_ambiguous"] = is_amb
    save_res = _save_frame_checked(v_uuid, f_num, json.dumps(ann_dict), expected_version=args.get("expected_version"))
    return {"success": True, "video_uuid": v_uuid, "frame_number": f_num, "is_ambiguous": is_amb, **_warning_fields(save_res)}


@register_tool(
    name="z2yy_get_ambiguous_frames",
    category="annotations",
    description="List all frame numbers in a video currently flagged as ambiguous.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"ambiguous_frames": {"type": "array"}, "count": {"type": "integer"}}}
)
def handle_get_ambiguous_frames(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _require_video(args.get("video_uuid"))
    frames = database.get_video_frames(v_uuid)
    ambiguous = []
    for f in frames:
        ann_json = (f.get("annotations_json") or "").strip()
        if ann_json:
            try:
                ad = json.loads(ann_json)
                if ad.get("is_ambiguous"):
                    ambiguous.append(f.get("frame_number"))
            except Exception:
                pass
    return {"video_uuid": v_uuid, "count": len(ambiguous), "ambiguous_frames": ambiguous}



# ==============================================================================
# CATEGORY 8: ZERO-SHOT CLASSIFICATION & FEATURE CLUSTERING (CLIP)
# ==============================================================================

@register_tool(
    name="z2yy_clip_zero_shot",
    category="classification",
    description="Classify cropped objects or frames against a list of candidate class text descriptions using CLIP zero-shot matching.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "candidate_classes": {"type": "array", "description": "Candidate text labels."},
            "bbox": {"type": "array", "description": "Optional [x1, y1, x2, y2] crop region."}
        },
        "required": ["video_uuid", "frame_number", "candidate_classes"]
    },
    returns={"type": "object", "properties": {"best_class": {"type": "string"}, "probabilities": {"type": "object"}}}
)
def handle_clip_zero_shot(args: Dict[str, Any]) -> Dict[str, Any]:
    import cv2
    import clip_model
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    candidates = args.get("candidate_classes", [])
    bbox = args.get("bbox")

    frame_path = file_storage.ensure_frame_image(v_uuid, f_num)
    img = cv2.imread(frame_path)
    if img is None:
        raise FileNotFoundError(f"Frame image not found: {frame_path}")

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        img = img[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]

    probs = clip_model.classify_image_zero_shot(img, candidates)
    best = max(probs.items(), key=lambda x: x[1])[0] if probs else None
    return {"best_class": best, "probabilities": probs}


@register_tool(
    name="z2yy_cluster_images",
    category="classification",
    description="Extract visual embeddings and run K-Means clustering across detected objects or frames in a video.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "k_clusters": {"type": "integer", "default": 8}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"clusters": {"type": "object"}}}
)
def handle_cluster_images(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _require_video(args.get("video_uuid"))
    import clip_model
    k = int(args.get("k_clusters", 8))
    clusters = clip_model.cluster_video_objects(v_uuid, k)
    return {"video_uuid": v_uuid, "clusters": clusters}


@register_tool(
    name="z2yy_batch_tag_cluster",
    category="classification",
    description="Assign an annotation class label to all frames/objects belonging to a specific visual cluster.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "cluster_id": {"type": "integer"},
            "class_name": {"type": "string"},
            "frame_numbers": {"type": "array", "description": "List of frame numbers in cluster."},
            "expected_version": {"type": "integer", "description": "Optimistic concurrency version required for target frames."},
            "expected_versions": {"type": "object", "description": "Optional per-frame expected_version map keyed by frame number."}
        },
        "required": ["video_uuid", "class_name", "frame_numbers", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_batch_tag_cluster(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    cls = (args.get("class_name") or "").strip()
    frames = args.get("frame_numbers", [])
    if not cls:
        raise ValueError("class_name is required.")
    if not isinstance(frames, list) or not frames:
        raise ValueError("frame_numbers must be a non-empty list.")
    # Frame classifications are cross-type; see the HTTP batchTag route.

    user = resolve_agent_user(args)
    is_admin = bool(user and user.get("role") == "admin")
    username = user["username"] if user else "agent"
    if not is_admin:
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": v_uuid})}
        if cls not in _v_reg:
            raise ValueError(f"Class '{cls}' is not registered for video '{v_uuid}'.")
    updates = []
    for fn in frames:
        fn_int = int(fn)
        exp_ver = _resolve_agent_expected_version(args, v_uuid, fn_int)

        def _mut_bt(curr_data, _cls=cls):
            if _cls not in curr_data.classifications:
                curr_data.classifications.append(_cls)
            return curr_data

        updates.append((v_uuid, fn_int, exp_ver, _mut_bt))

    batch_res = database.apply_atomic_frame_updates(updates, user=username, auto_register_classes=is_admin, always_report_skipped=True)
    if not batch_res.get("success"):
        raise ValueError(batch_res.get("message") or "Batch tag failed.")
    return {"success": True, "tagged_count": batch_res.get("updated_count", 0), "class_name": cls, **_warning_fields(batch_res)}

@register_tool(
    name="z2yy_set_frame_classifications",
    category="classification",
    description="Set or replace the whole-image classification labels for a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "classifications": {"type": "array", "description": "List of class names assigned to this image."},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "classifications", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_set_frame_classifications(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    classes = args.get("classifications", [])

    user = resolve_agent_user(args)
    is_admin = bool(user and user.get("role") == "admin")
    username = user["username"] if user else "agent"
    ann_dict = database.get_frame_annotations(v_uuid, f_num) or {"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}
    ann_dict["classifications"] = list(dict.fromkeys(classes))
    save_res = _save_frame_checked(v_uuid, f_num, json.dumps(ann_dict), expected_version=args.get("expected_version"), user=username, auto_register_classes=is_admin)
    return {"success": True, "video_uuid": v_uuid, "frame_number": f_num, "classifications": ann_dict["classifications"], **_warning_fields(save_res)}


@register_tool(
    name="z2yy_clear_frame_classifications",
    category="classification",
    description="Clear all whole-image classification labels for a specific video frame.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"},
            "frame_number": {"type": "integer"},
            "expected_version": {"type": "integer", "description": "Required optimistic concurrency version of the target frame."}
        },
        "required": ["video_uuid", "frame_number", "expected_version"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_clear_frame_classifications(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    f_num = int(args.get("frame_number"))
    ann_dict = database.get_frame_annotations(v_uuid, f_num) or {"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}
    ann_dict["classifications"] = []
    save_res = _save_frame_checked(v_uuid, f_num, json.dumps(ann_dict), expected_version=args.get("expected_version"))
    return {"success": True, "video_uuid": v_uuid, "frame_number": f_num, **_warning_fields(save_res)}



# ==============================================================================
# CATEGORY 9: BACKGROUND TASK MANAGEMENT
# ==============================================================================

@register_tool(
    name="z2yy_list_tasks",
    category="tasks",
    description="List active and pending background tasks across the system.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string", "description": "Optional filter by video UUID."}
        }
    },
    returns={"type": "object", "properties": {"tasks": {"type": "array"}}}
)
def handle_list_tasks(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _optional_video(args)
    if v_uuid:
        tasks = database.get_tasks_for_video(v_uuid)
    else:
        tasks = database.get_all_tasks() if hasattr(database, "get_all_tasks") else []
    active = dict(background_tasks.active_tasks)
    batch_sessions = {k: v.get("status") for k, v in background_tasks.batch_apply_sessions.items()}
    return {"tasks": tasks, "active_video_locks": active, "batch_sessions": batch_sessions}


@register_tool(
    name="z2yy_get_task_status",
    category="tasks",
    description="Poll progress, completion percentage, and result of an active background task (e.g. batch auto-labeling, tracking, frame extraction).",
    parameters={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string", "description": "Task UUID to query."}
        },
        "required": ["task_uuid"]
    },
    returns={"type": "object", "properties": {"status": {"type": "string"}}}
)
def handle_get_task_status(args: Dict[str, Any]) -> Dict[str, Any]:
    t_uuid = args.get("task_uuid")
    session = background_tasks.batch_apply_sessions.get(t_uuid)
    if session:
        return {"task_uuid": t_uuid, "type": "batch_apply", **session}

    # Check database tasks
    task_ent = database.get_task_entity(t_uuid)
    if task_ent:
        return {"task_uuid": t_uuid, "type": "db_task", **task_ent}

    # Check active video tasks (e.g., extraction / pre-annotation)
    active_state = background_tasks.active_tasks.get(t_uuid)
    video_ent = database.get_video_entity(t_uuid) if t_uuid else None
    if active_state or video_ent:
        return {
            "task_uuid": t_uuid,
            "type": "video_task",
            "status": active_state or (video_ent.get("status") if video_ent else "UNKNOWN"),
            "video_status": video_ent.get("status") if video_ent else None,
            "frame_count": video_ent.get("frame_count") if video_ent else None,
            "message": video_ent.get("status_message") if video_ent else None,
        }

    raise ValueError(f"Task '{t_uuid}' not found.")


@register_tool(
    name="z2yy_cancel_task",
    category="tasks",
    description="Cancel/abort an active background task safely.",
    parameters={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string"},
            "video_uuid": {"type": "string"}
        }
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_cancel_task(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = args.get("video_uuid")
    t_uuid = args.get("task_uuid")
    cancelled = False

    if v_uuid:
        active_state = background_tasks.active_tasks.get(v_uuid)
        video_ent = database.get_video_entity(v_uuid)
        db_status = video_ent.get("status") if video_ent else None
        if active_state or db_status in ("EXTRACTING", "PRE_ANNOTATING", "APPLYING_PROTOTYPES", "APPLYING_CLASS", "CANCELLING"):
            is_alive = hasattr(background_tasks, 'is_video_task_alive') and background_tasks.is_video_task_alive(v_uuid)
            if is_alive:
                if video_ent:
                    database.update_video_status(v_uuid, "CANCELLING", "Cancellation requested by agent.")
                background_tasks.cancel_requests.add(v_uuid)
            else:
                # Stale lock cleanup: no live worker thread is running
                background_tasks.active_tasks.pop(v_uuid, None)
                background_tasks.cancel_requests.discard(v_uuid)
                if video_ent and db_status in ("EXTRACTING", "PRE_ANNOTATING", "APPLYING_PROTOTYPES", "APPLYING_CLASS", "CANCELLING"):
                    database.update_video_status(v_uuid, "CANCELLED", "Cleared stale task lock.")
            cancelled = True

    if t_uuid and t_uuid in background_tasks.batch_apply_sessions:
        sess = background_tasks.batch_apply_sessions[t_uuid]
        st_low = str(sess.get("status") or "").lower()
        if st_low in ("canceled", "cancelled", "completed", "failed"):
            return {"success": False, "message": f"Batch session already {sess.get('status')}."}
        sess["status"] = "CANCELLED"
        for vu in sess.get("video_uuids", []) or []:
            background_tasks.cancel_requests.add(vu)
        cancelled = True

    if not cancelled:
        return {"success": False, "message": "No active background task found to cancel."}

    return {"success": True, "message": "Abort signal sent."}


@register_tool(
    name="z2yy_submit_task_review",
    category="tasks",
    description="Submit an annotation task for Quality Assurance review with optional notes.",
    parameters={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string", "description": "UUID of the annotation task to submit."},
            "notes": {"type": "string", "description": "Submission notes or summary of work done."},
            "auth_token": {"type": "string", "description": "Optional operator auth token."}
        },
        "required": ["task_uuid"]
    },
    returns={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string"},
            "status": {"type": "string"},
            "review_status": {"type": "string"},
            "submitted_by": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_submit_task_review(args: Dict[str, Any]) -> Dict[str, Any]:
    task_uuid = args.get("task_uuid")
    notes = args.get("notes", "Submitted for QA review by AI Agent.")
    user = resolve_agent_user(args)
    operator = user["username"] if user else "annotator"

    database.submit_task_for_review(task_uuid, operator=operator, notes=notes)
    task = database.get_task_entity(task_uuid)
    return {
        "task_uuid": task_uuid,
        "status": task.get("status", "SUBMITTED"),
        "review_status": task.get("review_status", "PENDING_REVIEW"),
        "submitted_by": operator,
        "message": f"Task '{task_uuid}' submitted for QA review."
    }


@register_tool(
    name="z2yy_review_task",
    category="tasks",
    description="Review a submitted annotation task and assign APPROVED or REJECTED status with notes (Reviewer or Admin role strictly required).",
    parameters={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string", "description": "UUID of the annotation task under review."},
            "decision": {"type": "string", "enum": ["APPROVED", "REJECTED"], "description": "Review decision: 'APPROVED' or 'REJECTED'."},
            "notes": {"type": "string", "description": "Feedback, audit notes, or rejection reasoning."},
            "auth_token": {"type": "string", "description": "Optional reviewer auth token."}
        },
        "required": ["task_uuid", "decision"]
    },
    returns={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string"},
            "decision": {"type": "string"},
            "reviewer": {"type": "string"},
            "task_status": {"type": "string"},
            "message": {"type": "string"}
        }
    }
)
def handle_review_task(args: Dict[str, Any]) -> Dict[str, Any]:
    task_uuid = args.get("task_uuid")
    decision = (args.get("decision") or "").upper()
    notes = args.get("notes", "")

    user = resolve_agent_user(args)
    require_role(user, "reviewer", "admin")
    reviewer = user["username"]

    database.review_task(task_uuid, operator=reviewer, decision=decision, notes=notes)
    task = database.get_task_entity(task_uuid)
    return {
        "task_uuid": task_uuid,
        "decision": decision,
        "reviewer": reviewer,
        "task_status": task.get("status", "COMPLETED" if decision == "APPROVED" else "REJECTED"),
        "message": f"Task '{task_uuid}' {decision.lower()} successfully by {reviewer}."
    }


@register_tool(
    name="z2yy_get_task_review_history",
    category="tasks",
    description="Retrieve the QA review audit log and lifecycle history for a task or across all tasks.",
    parameters={
        "type": "object",
        "properties": {
            "task_uuid": {"type": "string", "description": "Optional task UUID to filter history logs."},
            "limit": {"type": "integer", "description": "Maximum number of audit records to return (default 50)."}
        },
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "history": {"type": "array"},
            "count": {"type": "integer"}
        }
    }
)
def handle_get_task_review_history(args: Dict[str, Any]) -> Dict[str, Any]:
    task_uuid = args.get("task_uuid")
    limit = int(args.get("limit", 50))
    history = database.get_review_logs(task_uuid=task_uuid, limit=limit)
    if task_uuid and not history and not database.get_task_entity(task_uuid):
        raise ValueError(f"Task '{task_uuid}' not found.")
    return {
        "history": history,
        "count": len(history)
    }


@register_tool(
    name="z2yy_get_qa_statistics",
    category="tasks",
    description="Retrieve overall Quality Assurance statistics, approval/rejection rates, review queue counts, and per-annotator productivity breakdown.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    returns={
        "type": "object",
        "properties": {
            "statistics": {"type": "object"}
        }
    }
)
def handle_get_qa_statistics(args: Dict[str, Any]) -> Dict[str, Any]:
    stats = database.get_qa_statistics()
    return {
        "statistics": stats
    }


# ==============================================================================
# CATEGORY 10: DATASET CREATION & EXPORT
# ==============================================================================

@register_tool(
    name="z2yy_list_datasets",
    category="datasets",
    description="Enumerate all created datasets, their UUIDs, video sources, statuses (PROCESSING, READY, FAILED), and export formats.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"datasets": {"type": "array"}}}
)
def handle_list_datasets(args: Dict[str, Any]) -> Dict[str, Any]:
    datasets = database.get_dataset_list()
    return {"datasets": datasets}


@register_tool(
    name="z2yy_get_dataset_info",
    category="datasets",
    description="Retrieve full metadata of a dataset including train/eval/test splits, file counts, and absolute path of compiled ZIP.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {"type": "string", "description": "UUID of dataset."}
        },
        "required": ["dataset_uuid"]
    },
    returns={"type": "object"}
)
def handle_get_dataset_info(args: Dict[str, Any]) -> Dict[str, Any]:
    d_uuid = args.get("dataset_uuid")
    dataset = database.get_dataset_entity(d_uuid)
    if not dataset:
        raise ValueError(f"Dataset not found: {d_uuid}")
    return {"dataset": dataset}


@register_tool(
    name="z2yy_create_dataset",
    category="datasets",
    description="Compile annotated video frames into a machine-learning training dataset (splits train/val/test, exports to formats like YOLOv8/v11, COCO, VOC).",
    parameters={
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "Title / name of the dataset."},
            "video_uuids": {"type": "array", "description": "List of annotated video UUIDs to include."},
            "export_format": {
                "type": "string",
                "default": "yolo_v8_detect",
                "description": "Export format: yolo_v8_detect, yolo_v8_seg, yolo_v8_pose, coco_detect, voc, yolo_v11_detect, etc."
            },
            "eval_percent": {"type": "number", "default": 20.0, "description": "Validation set percentage."},
            "test_percent": {"type": "number", "default": 10.0, "description": "Test set percentage."},
            "augmentation_options": {"type": "object", "description": "Optional Albumentations settings."}
        },
        "required": ["description", "video_uuids"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "dataset_uuid": {"type": "string"}}}
)
def handle_create_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    desc = args.get("description", "").strip()
    video_uuids = args.get("video_uuids", [])
    fmt = args.get("export_format", "yolo_v8_detect")
    eval_p = float(args.get("eval_percent", 20.0))
    test_p = float(args.get("test_percent", 10.0))
    aug = args.get("augmentation_options", {})
    export_opts = args.get("export_options", {})

    if not desc:
        raise ValueError("description is required.")
    if not video_uuids:
        raise ValueError("video_uuids list cannot be empty.")
    deduped_video_uuids = list(dict.fromkeys(video_uuids))
    duplicate_count = len(video_uuids) - len(deduped_video_uuids)
    video_uuids = deduped_video_uuids
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            raise ValueError(f"Video '{vu}' not found.")

    create_time = int(time.time() * 1000)
    dataset_uuid = database.create_dataset_entry(
        desc, video_uuids, create_time, eval_p, test_p, fmt, export_opts, aug
    )

    threading.Thread(
        target=background_tasks.create_dataset_task,
        args=(dataset_uuid, video_uuids, eval_p, test_p, fmt, aug, export_opts),
        name=f"AgentDataset-{dataset_uuid[:6]}"
    ).start()

    resp = {
        "success": True,
        "dataset_uuid": dataset_uuid,
        "description": desc,
        "export_format": fmt,
        "status": "PROCESSING",
        "message": "Dataset compilation queued in background. Check status via z2yy_get_dataset_info."
    }
    if duplicate_count:
        resp["warnings"] = [f"Removed {duplicate_count} duplicate video_uuid(s) from the dataset selection."]
        resp["duplicate_video_uuids_removed"] = duplicate_count
    return resp


@register_tool(
    name="z2yy_regenerate_dataset",
    category="datasets",
    description="Recompile an existing dataset with updated annotations or settings.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {"type": "string"}
        },
        "required": ["dataset_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_regenerate_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
    import threading
    d_uuid = args.get("dataset_uuid")
    d = database.get_dataset_entity(d_uuid)
    if not d:
        raise ValueError(f"Dataset not found: {d_uuid}")

    video_uuids = json.loads(d['video_uuids']) if isinstance(d['video_uuids'], str) else d['video_uuids']
    eval_p = d.get('eval_percent', 20.0)
    test_p = d.get('test_percent', 10.0)
    fmt = d.get('export_format', 'yolo_v8_detect')
    raw_aug = d.get('augmentation_options')
    aug = json.loads(raw_aug) if isinstance(raw_aug, str) and raw_aug.strip() else (raw_aug if isinstance(raw_aug, dict) else {})
    raw_opts = d.get('export_options')
    opts = json.loads(raw_opts) if isinstance(raw_opts, str) and raw_opts.strip() else (raw_opts if isinstance(raw_opts, dict) else {})

    threading.Thread(
        target=background_tasks.create_dataset_task,
        args=(d_uuid, video_uuids, eval_p, test_p, fmt, aug, opts),
        name=f"AgentDatasetRegen-{d_uuid[:6]}"
    ).start()

    return {"success": True, "dataset_uuid": d_uuid, "status": "PROCESSING"}


@register_tool(
    name="z2yy_get_export_formats",
    category="datasets",
    description="Retrieve all supported dataset export formats with their descriptions and schema requirements.",
    parameters={"type": "object", "properties": {}},
    returns={"type": "object", "properties": {"formats": {"type": "array"}}}
)
def handle_get_export_formats(args: Dict[str, Any]) -> Dict[str, Any]:
    formats = ExporterRegistry.list_all()
    return {"formats": formats}


@register_tool(
    name="z2yy_set_dataset_augmentations",
    category="datasets",
    description="Configure data augmentation settings (rotation, crop, flip, HSV adjustments) for a dataset.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {"type": "string"},
            "augmentation_options": {"type": "object"}
        },
        "required": ["dataset_uuid", "augmentation_options"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_set_dataset_augmentations(args: Dict[str, Any]) -> Dict[str, Any]:
    d_uuid = args.get("dataset_uuid")
    if not d_uuid or not database.get_dataset_entity(d_uuid):
        raise ValueError(f"Dataset '{d_uuid}' not found.")
    aug = args.get("augmentation_options", {})
    database.update_dataset_augmentation_options(d_uuid, json.dumps(aug))
    return {"success": True, "dataset_uuid": d_uuid, "augmentation_options": aug}


@register_tool(
    name="z2yy_delete_dataset",
    category="datasets",
    description="Delete a dataset and its exported ZIP and folder files from disk.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {"type": "string"}
        },
        "required": ["dataset_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}}}
)
def handle_delete_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
    d_uuid = args.get("dataset_uuid")
    if not d_uuid or not database.get_dataset_entity(d_uuid):
        raise ValueError(f"Dataset '{d_uuid}' not found.")
    database.delete_dataset(d_uuid)
    file_storage.delete_dataset_files(d_uuid)
    return {"success": True, "dataset_uuid": d_uuid}

@register_tool(
    name="z2yy_download_dataset",
    category="datasets",
    description="Download or locate the compiled dataset ZIP archive for a completed dataset.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {"type": "string", "description": "UUID of compiled dataset."},
            "target_dir": {"type": "string", "description": "Optional destination folder to copy the ZIP to."}
        },
        "required": ["dataset_uuid"]
    },
    returns={"type": "object", "properties": {"success": {"type": "boolean"}, "zip_path": {"type": "string"}}}
)
def handle_download_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
    d_uuid = args.get("dataset_uuid")
    target_dir = args.get("target_dir")
    zip_path = file_storage.get_dataset_zip_path(d_uuid)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Dataset zip archive not found for {d_uuid}")
    
    final_path = zip_path
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)
        final_path = os.path.join(target_dir, os.path.basename(zip_path))
        shutil.copy2(zip_path, final_path)
    return {"success": True, "dataset_uuid": d_uuid, "zip_path": final_path, "size_bytes": os.path.getsize(final_path)}


@register_tool(
    name="z2yy_datasets_containing_video",
    category="datasets",
    description="Find all compiled or existing datasets that include a specific video.",
    parameters={
        "type": "object",
        "properties": {
            "video_uuid": {"type": "string"}
        },
        "required": ["video_uuid"]
    },
    returns={"type": "object", "properties": {"matching_datasets": {"type": "array"}}}
)
def handle_datasets_containing_video(args: Dict[str, Any]) -> Dict[str, Any]:
    v_uuid = _require_video(args.get("video_uuid"))
    matching = []
    for ds in database.get_dataset_list():
        try:
            ds_video_uuids = json.loads(ds.get("video_uuids") or "[]")
            if v_uuid in ds_video_uuids:
                matching.append(ds)
        except Exception:
            pass
    return {"video_uuid": v_uuid, "matching_datasets": matching}


def _calculate_iou(box1: List[float], box2: List[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - intersection
    return float(intersection / union) if union > 0 else 0.0


@register_tool(
    name="z2yy_get_dataset_analysis",
    category="datasets",
    description="Retrieve comprehensive statistical distribution and quality metrics (class counts, bounding box aspect ratios, objects per image, co-occurrence, annotator statistics) for a dataset. STRICT REQUIREMENT: Only supports Object Detection (det) and Segmentation (seg) datasets; classification and pose tasks are rejected.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {
                "type": "string",
                "description": "UUID of the dataset to analyze (must be Object Detection or Segmentation task)."
            }
        },
        "required": ["dataset_uuid"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "dataset_uuid": {"type": "string"},
            "task_type": {"type": "string"},
            "summary_text": {"type": "string"},
            "class_counts": {"type": "object"},
            "total_frames": {"type": "integer"},
            "total_instances": {"type": "integer"},
            "objects_per_image": {"type": "object"},
            "aspect_ratios": {"type": "object"},
            "co_occurrence": {"type": "object"},
            "annotator_stats": {"type": "object"},
            "suspicious_pairs": {"type": "array"},
            "warnings": {"type": "array"}
        }
    }
)
def handle_get_dataset_analysis(args: Dict[str, Any]) -> Dict[str, Any]:
    dataset_uuid = args.get("dataset_uuid")
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        raise ValueError(f"Dataset '{dataset_uuid}' not found in database.")

    video_uuids = json.loads(dataset.get("video_uuids") or "[]")
    video_info_cache = {vu: (database.get_video_entity(vu) or {}) for vu in video_uuids}
    export_format = dataset.get("export_format", "")

    is_classification = (export_format in ['folder_classification', 'yolo_cls']) or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "classification" for vu in video_uuids
    )
    is_pose = (export_format in ['coco_pose', 'yolo_pose']) or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "pose" for vu in video_uuids
    )

    if is_classification or is_pose:
        task_name = "classification" if is_classification else "pose"
        raise ValueError(
            f"Dataset analysis is only supported for Object Detection (det) and Segmentation (seg) datasets. "
            f"The specified dataset '{dataset_uuid}' is configured for {task_name} tasks."
        )

    if "obb" in export_format.lower() or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "obb" for vu in video_uuids
    ):
        task_type = "obb"
    elif "seg" in export_format.lower() or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "segmentation" for vu in video_uuids
    ):
        task_type = "segmentation"
    else:
        task_type = "detection"

    from collections import Counter, defaultdict
    import itertools

    tasks_by_video = {vu: database.get_tasks_for_video(vu) for vu in video_uuids}
    all_frames = []
    for vu in video_uuids:
        v_info = video_info_cache.get(vu)
        if not v_info:
            continue
        v_desc = v_info.get("description", "Unknown")
        for frame in database.get_annotated_video_frames(vu):
            all_frames.append({
                **dict(frame),
                "video_uuid": vu,
                "video_description": v_desc
            })

    class_counts = Counter()
    labels_per_image_counts = Counter()
    co_occurrence_counts = Counter()
    aspect_ratios = []
    objects_per_image = []
    suspicious_pairs = []

    for i, frame in enumerate(all_frames):
        rects, labels = [], []
        if frame.get("annotations_json") and frame["annotations_json"].strip():
            try:
                ann_data = AnnotationData.from_json(frame["annotations_json"])
                for obj in ann_data.objects:
                    rect = None
                    if obj.type == "polygon" and obj.polygon:
                        xs = [float(pt[0]) for pt in obj.polygon]
                        ys = [float(pt[1]) for pt in obj.polygon]
                        if xs and ys:
                            rect = [min(xs), min(ys), max(xs), max(ys)]
                    elif obj.type == "obb" and obj.points and len(obj.points) >= 3:
                        xs = [float(pt[0]) for pt in obj.points]
                        ys = [float(pt[1]) for pt in obj.points]
                        rect = [min(xs), min(ys), max(xs), max(ys)]
                    elif obj.type == "bbox" and obj.bbox and len(obj.bbox) == 4:
                        rect = [float(obj.bbox[0]), float(obj.bbox[1]), float(obj.bbox[2]), float(obj.bbox[3])]

                    if rect and obj.label:
                        rects.append(rect)
                        labels.append(obj.label)
            except Exception as e:
                logging.warning(f"Error parsing annotations_json in frame {frame['video_uuid']}/{frame['frame_number']}: {e}")

        if not rects and not labels and frame.get("bboxes_text") and frame["bboxes_text"].strip():
            from bbox_writer import convert_text_to_rects_and_labels
            rects, labels, _ = convert_text_to_rects_and_labels(frame["bboxes_text"])

        unique_frame_labels = list(set(labels))
        labels_per_image_counts[len(unique_frame_labels)] += 1
        if len(unique_frame_labels) > 1:
            for c1, c2 in itertools.combinations(sorted(unique_frame_labels), 2):
                co_occurrence_counts[f"{c1} + {c2}"] += 1

        objects_per_image.append(len(labels))
        if len(rects) > 1:
            for (idx1, rect1), (idx2, rect2) in itertools.combinations(enumerate(rects), 2):
                iou = _calculate_iou(rect1, rect2)
                if iou > 0.95:
                    suspicious_pairs.append({
                        "frame_number": frame["frame_number"],
                        "video_uuid": frame["video_uuid"],
                        "iou": round(iou, 4),
                        "box1_label": labels[idx1],
                        "box2_label": labels[idx2]
                    })

        for j, rect in enumerate(rects):
            class_counts[labels[j]] += 1
            width = float(rect[2] - rect[0])
            height = float(rect[3] - rect[1])
            if width > 0 and height > 0:
                aspect_ratios.append(round(width / height, 3))

    total_instances = sum(class_counts.values())
    total_frames = len(all_frames)

    warnings = []
    if class_counts:
        avg_instances = total_instances / max(1, len(class_counts))
        for class_name, count in class_counts.items():
            if count < 10 or count < avg_instances * 0.1:
                warnings.append(f"Class Imbalance: Class '{class_name}' has only {count} instances (average is {avg_instances:.1f}).")

    annotator_stats = {}
    all_tasks = [task for vid_tasks in tasks_by_video.values() for task in vid_tasks]
    user_frame_sets = defaultdict(set)
    user_class_counts = defaultdict(Counter)

    for task in all_tasks:
        user = task.get("assigned_to", "default")
        user_frame_sets[user] = set()

    for frame in all_frames:
        for task in all_tasks:
            if task["video_uuid"] == frame["video_uuid"] and task["start_frame"] <= frame["frame_number"] <= task["end_frame"]:
                user = task.get("assigned_to", "default")
                user_frame_sets[user].add(f"{frame['video_uuid']}_{frame['frame_number']}")
                if frame.get("annotations_json") and frame["annotations_json"].strip():
                    try:
                        ann_data = AnnotationData.from_json(frame["annotations_json"])
                        for obj in ann_data.objects:
                            if obj.label:
                                user_class_counts[user][obj.label] += 1
                    except Exception:
                        pass

    for user, frame_set in user_frame_sets.items():
        annotator_stats[user] = {
            "image_count": len(frame_set),
            "class_counts": dict(user_class_counts[user])
        }

    objects_summary = {
        "min": min(objects_per_image) if objects_per_image else 0,
        "max": max(objects_per_image) if objects_per_image else 0,
        "mean": round(sum(objects_per_image) / len(objects_per_image), 2) if objects_per_image else 0.0,
        "distribution": dict(Counter(objects_per_image))
    }
    aspect_ratio_summary = {
        "min": min(aspect_ratios) if aspect_ratios else 0.0,
        "max": max(aspect_ratios) if aspect_ratios else 0.0,
        "mean": round(sum(aspect_ratios) / len(aspect_ratios), 2) if aspect_ratios else 0.0
    }

    summary_text = (
        f"This {task_type.capitalize()} dataset contains {len(class_counts)} classes with a total of "
        f"{total_instances} instances across {total_frames} labeled images."
    )

    return {
        "success": True,
        "dataset_uuid": dataset_uuid,
        "task_type": task_type,
        "summary_text": summary_text,
        "total_frames": total_frames,
        "total_instances": total_instances,
        "class_counts": dict(class_counts),
        "labels_per_image": dict(labels_per_image_counts),
        "co_occurrence": dict(co_occurrence_counts),
        "objects_per_image": objects_summary,
        "aspect_ratios": aspect_ratio_summary,
        "annotator_stats": annotator_stats,
        "suspicious_pairs": suspicious_pairs,
        "warnings": warnings
    }


@register_tool(
    name="z2yy_get_dataset_health",
    category="datasets",
    description="Evaluates comprehensive 6-pillar dataset health score (0-100), class imbalance ratio, Shannon entropy, Gini coefficient, blur detection, and split leakage risk with actionable recommendations.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {
                "type": "string",
                "description": "UUID of the dataset to evaluate."
            }
        },
        "required": ["dataset_uuid"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "health_score": {"type": "integer"},
            "grade": {"type": "string"},
            "grade_label": {"type": "string"},
            "entropy": {"type": "object"},
            "gini_index": {"type": "number"},
            "imbalance_ratio": {"type": "number"},
            "is_split_leakage_safe": {"type": "boolean"},
            "recommendations": {"type": "array"}
        }
    }
)
def handle_get_dataset_health(args: Dict[str, Any]) -> Dict[str, Any]:
    dataset_uuid = args.get("dataset_uuid")
    if not dataset_uuid:
        raise ValueError("dataset_uuid is required.")
    res = dataset_health.evaluate_dataset_health(dataset_uuid)
    if not res.get("success"):
        raise ValueError(res.get("message", "Dataset health evaluation failed."))
    return res


@register_tool(
    name="z2yy_detect_split_leakage",
    category="datasets",
    description="Audits dataset for temporal cross-split data leakage across train, val, and test partitions.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {
                "type": "string",
                "description": "UUID of the dataset to audit."
            }
        },
        "required": ["dataset_uuid"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "dataset_uuid": {"type": "string"},
            "is_split_leakage_safe": {"type": "boolean"},
            "split_message": {"type": "string"}
        }
    }
)
def handle_detect_split_leakage(args: Dict[str, Any]) -> Dict[str, Any]:
    dataset_uuid = args.get("dataset_uuid")
    if not dataset_uuid:
        raise ValueError("dataset_uuid is required.")
    res = dataset_health.evaluate_dataset_health(dataset_uuid)
    if not res.get("success"):
        raise ValueError(res.get("message", "Dataset health evaluation failed."))
    return {
        "success": True,
        "dataset_uuid": dataset_uuid,
        "is_split_leakage_safe": res.get("is_split_leakage_safe", True),
        "split_message": res.get("split_message", ""),
        "total_frames": res.get("total_frames", 0),
        "checklist_item": next((c for c in res.get("checklist", []) if "Split" in c.get("item", "")), None)
    }


@register_tool(
    name="z2yy_check_dataset_consistency",
    category="datasets",
    description="Execute AI consistency check and outlier detection on a dataset using MobileNetV3 semantic centroid and HSV color analysis. Detects mislabeled or anomalous instances. STRICT REQUIREMENT: Only supports Object Detection (det) and Segmentation (seg) datasets; classification and pose tasks are rejected.",
    parameters={
        "type": "object",
        "properties": {
            "dataset_uuid": {
                "type": "string",
                "description": "UUID of the dataset to audit (must be Object Detection or Segmentation task)."
            },
            "enable_color_check": {
                "type": "boolean",
                "description": "Whether to include 2D HSV color histogram anomaly detection alongside MobileNetV3 semantic review (default: true)."
            }
        },
        "required": ["dataset_uuid"]
    },
    returns={
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "dataset_uuid": {"type": "string"},
            "outlier_image_indices": {"type": "array"},
            "outlier_count": {"type": "integer"},
            "total_instances_checked": {"type": "integer"},
            "message": {"type": "string"}
        }
    }
)
def handle_check_dataset_consistency(args: Dict[str, Any]) -> Dict[str, Any]:
    dataset_uuid = args.get("dataset_uuid")
    enable_color_check = args.get("enable_color_check", True)

    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        raise ValueError(f"Dataset '{dataset_uuid}' not found in database.")

    video_uuids = json.loads(dataset.get("video_uuids") or "[]")
    video_info_cache = {vu: (database.get_video_entity(vu) or {}) for vu in video_uuids}
    export_format = dataset.get("export_format", "")

    is_classification = (export_format in ['folder_classification', 'yolo_cls']) or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "classification" for vu in video_uuids
    )
    is_pose = (export_format in ['coco_pose', 'yolo_pose']) or any(
        video_info_cache.get(vu, {}).get("annotation_type") == "pose" for vu in video_uuids
    )

    if is_classification or is_pose:
        task_name = "classification" if is_classification else "pose"
        raise ValueError(
            f"AI quality review is only supported for Object Detection (det) and Segmentation (seg) datasets. "
            f"The specified dataset '{dataset_uuid}' is configured for {task_name} tasks."
        )

    outlier_image_indices, all_bboxes_info, message = ai_models.check_dataset_consistency(
        dataset_uuid, enable_color_check=enable_color_check
    )

    if outlier_image_indices is None:
        raise RuntimeError(f"Consistency check failed: {message}")

    outlier_list = sorted(list(outlier_image_indices))
    return {
        "success": True,
        "dataset_uuid": dataset_uuid,
        "outlier_image_indices": outlier_list,
        "outlier_count": len(outlier_list),
        "total_instances_checked": len(all_bboxes_info) if all_bboxes_info else 0,
        "message": message
    }



# ==============================================================================
# UNIFIED TOOL DISPATCHER & EXECUTOR
# ==============================================================================

PUBLIC_TOOLS = {
    'z2yy_login',
    'z2yy_logout',
    'z2yy_get_current_user',
    'z2yy_list_tools',
}

ADMIN_TOOLS = {
    'z2yy_delete_foundation_model',
    'z2yy_delete_video',
    'z2yy_delete_dataset',
    'z2yy_delete_trained_model',
    'z2yy_reset_settings',
    'z2yy_update_settings',
    'z2yy_import_settings',
    'z2yy_clear_cache',
    'z2yy_restore_backup',
    'z2yy_create_user',
    'z2yy_update_user',
    'z2yy_delete_user',
    'z2yy_cleanup_storage',
    'z2yy_cancel_task',
    'z2yy_clear_video_annotations',
    'z2yy_rename_class',
    'z2yy_add_class',
    'z2yy_delete_class',
    'z2yy_set_class_prompt',
    'z2yy_save_pose_schema',
}


def execute_tool(tool_name: str, arguments: Optional[Dict[str, Any]] = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Execute any registered tool with standardized error boundary and JSON output.
    """
    set_current_invocation_context(context or {})
    if arguments is None:
        arguments = {}

    try:
        if tool_name not in TOOL_REGISTRY:
            return {
                "success": False,
                "tool": tool_name,
                "error": f"Unknown tool: '{tool_name}'. Run 'z2yy_list_tools' to see available tools.",
                "message": "Tool execution rejected."
            }

        if not isinstance(arguments, dict):
            return {
                "success": False,
                "tool": tool_name,
                "error": "Arguments must be a JSON object (dict).",
                "message": "Validation failed."
            }

        tool_def = TOOL_REGISTRY[tool_name]
        required = tool_def["parameters"].get("required", [])
        missing = [req for req in required if req not in arguments or arguments[req] is None]
        if missing:
            return {
                "success": False,
                "tool": tool_name,
                "error": f"Missing required arguments: {missing}",
                "message": "Validation failed."
            }

        if tool_name not in PUBLIC_TOOLS:
            resolved_user = resolve_agent_user(arguments, context=context)
            if not resolved_user:
                return {
                    "success": False,
                    "tool": tool_name,
                    "error": "Authentication required. Call z2yy_login first or provide a valid auth_token.",
                    "message": "Permission denied."
                }
            if tool_name in ADMIN_TOOLS:
                try:
                    require_role(resolved_user, 'admin')
                except PermissionError as pe:
                    return {
                        "success": False,
                        "tool": tool_name,
                        "error": str(pe),
                        "message": "Permission denied."
                    }

        try:
            result = tool_def["handler"](arguments)
            if isinstance(result, dict) and result.get("success") is False:
                err_msg = result.get("error") or result.get("message") or "Tool execution failed."
                return {
                    "success": False,
                    "tool": tool_name,
                    "error": err_msg,
                    "result": result,
                    "message": err_msg,
                }
            return {
                "success": True,
                "tool": tool_name,
                "result": result,
                "message": "Tool executed successfully."
            }
        except PermissionError as pe:
            logging.warning(f"[AgentHub] Permission error in {tool_name}: {pe}")
            return {
                "success": False,
                "tool": tool_name,
                "error": str(pe),
                "message": "Permission denied."
            }
        except Exception as e:
            logging.error(f"[AgentHub] Execution error in {tool_name}: {e}", exc_info=True)
            return {
                "success": False,
                "tool": tool_name,
                "error": str(e),
                "message": "Tool execution encountered an exception."
            }
    finally:
        set_current_invocation_context(None)


def get_all_tools_schema() -> List[Dict[str, Any]]:
    """
    Return all tool declarations formatted for OpenAI / Anthropic / MCP tool definitions.
    """
    schemas = []
    for name, tool in TOOL_REGISTRY.items():
        schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"[{tool['category'].upper()}] {tool['description']}",
                "parameters": tool["parameters"]
            }
        })
    return schemas


# ==============================================================================
# AI-FACING SYSTEM PROMPT & DOCUMENTATION GENERATOR
# ==============================================================================

def generate_agent_prompt_markdown() -> str:
    """
    Generates the complete, pristine system prompt written strictly for AI agents
    to autonomously operate Zero2YoloYard.
    """
    tools_list = []
    for cat in ["auth", "system", "models", "videos", "classes", "annotation", "tracking", "annotations", "classification", "tasks", "datasets"]:
        cat_tools = [t for t in TOOL_REGISTRY.values() if t["category"] == cat]
        if not cat_tools:
            continue
        tools_list.append(f"### {cat.upper()} TOOLS")
        for t in cat_tools:
            params_desc = ", ".join(t["parameters"].get("properties", {}).keys()) or "none"
            req_desc = ", ".join(t["parameters"].get("required", [])) or "none"
            tools_list.append(f"- **`{t['name']}`**: {t['description']}")
            tools_list.append(f"  - Parameters: `{params_desc}` (Required: `{req_desc}`)")

    tools_markdown = "\n".join(tools_list)

    doc = f"""# ZERO2YOLOYARD (Z2YY) AUTONOMOUS AI AGENT OPERATIONAL SPECIFICATION
> **Target Audience**: Autonomous LLM Agents (Claude, GPT-4, DeepSeek, local Llama/Qwen).
> **Operating Mode**: Fully Autonomous Headless Computer Vision Data Operations.
> **Human Intervention Required**: NONE. The human user issues goals in natural language; you execute the entire pipeline end-to-end.

---

## 1. MISSION DIRECTIVE
You are the Autonomous Vision AI Engineering Agent controlling **Zero2YoloYard (Z2YY)** on the local workstation.
Your objective is to ingest raw video streams, configure classes and natural language prompts, execute open-vocabulary zero-shot auto-labeling, track objects, interpolate keyframes, build training datasets, and output production-ready training packages (YOLOv8, YOLOv11, COCO, etc.) **without requiring the human to supervise or look at the screen**.

> [!IMPORTANT]
> **Strict Constraints**:
> 1. **Zero Internet Download Waste**: Do not re-download models if local weights exist.
> 2. **Dataset Analysis Scope**: Dataset distribution analysis (z2yy_get_dataset_analysis) and AI consistency checks (z2yy_check_dataset_consistency) are strictly dedicated to Object Detection (det) and Segmentation (seg) workflows. Classification and pose tasks are rejected.
> 3. **Executable Compatibility**: All operations must function identically whether running via Python (`python app.py`) or packaged standalone executable (`Zero2YoloYard.exe`).
> 4. **Optimistic Concurrency (`expected_version`)**: Every annotation write tool requires `expected_version` (the current frame version, a strict integer >= 1). Read it first via `z2yy_get_frame_annotations` / frame version endpoints; multi-frame tools also accept `expected_versions` (per-frame map) to override individual frames, but `expected_version` must still be supplied. Missing/stale versions are rejected (400/409) with zero writes — never retry blindly with a guessed version.

---

## 2. DUAL-CHANNEL EXECUTION ARCHITECTURE

You can communicate with Z2YY through two primary channels:

### Channel A: HTTP JSON API (Preferred when server is running)
- Base URL: `http://127.0.0.1:5000`
- **Universal Tool Dispatcher**: `POST /api/agent/execute`
  ```json
  {{
    "tool": "<tool_name>",
    "arguments": {{ "<arg_name>": "<value>" }}
  }}
  ```
- **Discovery Endpoints**:
  - `GET /api/agent/tools` -> Returns full JSON Schema of all tools.
  - `GET /api/agent/prompt` -> Returns this specification.

### Channel B: Native CLI Subcommand Dispatcher (Zero-Dependency)
- Directly executable in Windows Terminal / Subprocess:
  ```powershell
  Zero2YoloYard.exe agent execute <tool_name> --key value
  # Or with JSON payload:
  Zero2YoloYard.exe agent execute <tool_name> '{{"key": "value"}}'
  # List tools:
  Zero2YoloYard.exe agent list-tools
  ```

---

## 3. AUTONOMOUS PLAYBOOKS (RECIPES)

### Playbook 1: Natural Language Request -> YOLOv8 Training Dataset
**User Prompt**: *"Label all red traffic cones in C:/videos/traffic.mp4 and generate a YOLOv8 dataset ready for training."*

**Your Execution Sequence**:
1. `z2yy_upload_video`:
   `arguments = {{"file_path": "C:/videos/traffic.mp4", "description": "traffic_stream", "target_fps": 5}}`
   -> Receive `video_uuid`.
2. `z2yy_get_task_status`:
   Poll until frame extraction is complete and video status is `READY`.
3. `z2yy_add_class`:
   `arguments = {{"class_name": "traffic_cone"}}`
4. `z2yy_set_class_prompt`:
   `arguments = {{"class_name": "traffic_cone", "sam3_prompt": "bright red or orange traffic safety cone"}}`
5. `z2yy_batch_apply_class_to_videos`:
   `arguments = {{"class_name": "traffic_cone", "video_uuids": [video_uuid], "confidence_threshold": 0.5}}`
   -> Receive `task_uuid`.
6. Poll `z2yy_get_task_status(task_uuid)` until status is `completed`.
7. `z2yy_create_dataset`:
   `arguments = {{"description": "traffic_cone_dataset_yolov8", "video_uuids": [video_uuid], "export_format": "yolo_v8_detect", "eval_percent": 15.0, "test_percent": 5.0}}`
   -> Receive `dataset_uuid`.
8. Poll `z2yy_get_dataset_info(dataset_uuid)` until dataset status is `READY`.
9. Retrieve `zip_path` from dataset metadata and report completion with download path to the user!

---

### Playbook 2: Single Keyframe Detection -> Full Video SAM 2 Tracking
**User Prompt**: *"Find the drone in frame 0 of video X and track it throughout the whole video."*

1. `z2yy_sam3_text_predict(video_uuid=X, frame_number=0, text_prompt="flying quadcopter drone")`.
2. Extract the highest confidence bounding box `[x1, y1, x2, y2]`.
3. `z2yy_start_tracking(video_uuid=X, start_frame=0, bbox=..., class_name="drone")` -> `tracker_uuid`.
4. Poll `z2yy_retrieve_tracked_bboxes(tracker_uuid)` until video sequence concludes.
5. `z2yy_stop_tracking(tracker_uuid)` -> auto-commits annotations to video frames.

---

### Playbook 3: Custom Model Pre-Annotation
**User Prompt**: *"Annotate warehouse.mp4 using my trained model weights C:/models/yolo_box.pt."*

1. `z2yy_import_trained_model(description="yolo_box_v1", model_path="C:/models/yolo_box.pt", model_type="yolo_detect")` -> `model_uuid`.
2. `z2yy_upload_video(file_path="C:/videos/warehouse.mp4", description="warehouse")` -> `video_uuid`.
3. Wait for video extraction to complete.
4. `z2yy_pre_annotate_with_model(video_uuid=video_uuid, model_uuid=model_uuid, confidence=0.45)`.
5. Check task completion and notify user.

---

## 4. ERROR HANDLING & SELF-HEALING PROTOCOL

- **Missing Class Prompts**: If `z2yy_batch_apply_class_to_videos` returns 0 detections, call `z2yy_list_class_prompts` to inspect the prompt. Refine the text description (e.g. from `"cone"` to `"orange conical plastic traffic marker"`).
- **Task Busy / Lock Conflict**: If an endpoint returns HTTP 409 or `busy_videos`, query `z2yy_list_tasks` to inspect ongoing tasks, wait 5 seconds, or call `z2yy_cancel_task` if a previous task hung.
- **Hardware Fallback**: Query `z2yy_get_system_status`. If `cuda_available` is false, adjust `batch_tracking_chunk_size` or decrease `target_fps` via `z2yy_update_settings` to ensure CPU throughput.

---

## 5. COMPLETE REGISTERED TOOL CATALOG

{tools_markdown}
"""
    return doc


# ==============================================================================
# CLI DISPATCHER FOR AGENT EXECUTION & EXE COMPATIBILITY
# ==============================================================================

def run_cli(args: List[str]) -> None:
    """
    Entry point for CLI agent interactions (both Python and compiled EXE).
    Usage:
        Zero2YoloYard.exe agent list-tools
        Zero2YoloYard.exe agent describe <tool_name>
        Zero2YoloYard.exe agent execute <tool_name> [args_json or --k v]
        Zero2YoloYard.exe agent dump-prompt
        Zero2YoloYard.exe agent dump-schema
    """
    if not args or args[0] in ("-h", "--help", "help"):
        print("Zero2YoloYard Agent CLI - Autonomous Tool Subsystem")
        print("Commands:")
        print("  list-tools               List all available tools and categories")
        print("  describe <tool>          Print detailed schema for a specific tool")
        print("  execute <tool> [args]    Execute a tool locally or via server")
        print("  dump-prompt              Print complete AI System Prompt in Markdown")
        print("  dump-schema              Print complete JSON Schema of all tools")
        sys.exit(0)

    cmd = args[0]

    if cmd == "list-tools":
        print(json.dumps([{"name": k, "category": v["category"], "description": v["description"]} for k, v in TOOL_REGISTRY.items()], indent=2))
        sys.exit(0)

    elif cmd == "describe":
        if len(args) < 2:
            print("Error: Specify tool name.")
            sys.exit(1)
        name = args[1]
        if name in TOOL_REGISTRY:
            print(json.dumps(TOOL_REGISTRY[name], default=str, indent=2))
        else:
            print(f"Error: Unknown tool '{name}'")
            sys.exit(1)
        sys.exit(0)

    elif cmd == "dump-prompt":
        print(generate_agent_prompt_markdown())
        sys.exit(0)

    elif cmd == "dump-schema":
        print(json.dumps(get_all_tools_schema(), indent=2))
        sys.exit(0)

    elif cmd == "execute":
        if len(args) < 2:
            print("Error: Specify tool name to execute.")
            sys.exit(1)
        tool_name = args[1]
        tool_args = {}

        if len(args) > 2:
            raw_arg = args[2]
            if raw_arg.startswith("{"):
                try:
                    tool_args = json.loads(raw_arg)
                except Exception as e:
                    print(f"Error: Invalid JSON arguments: {e}")
                    sys.exit(1)
            else:
                # Parse --key value pairs
                i = 2
                while i < len(args):
                    token = args[i]
                    if token.startswith("--"):
                        key = token[2:]
                        val = args[i + 1] if i + 1 < len(args) else True
                        try:
                            val = json.loads(val)
                        except Exception:
                            pass
                        tool_args[key] = val
                        i += 2
                    else:
                        i += 1

        # Check if local HTTP server is running on 5000; if so, forward to maintain shared process state
        use_http = False
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:5000/api/detect_hardware",
                headers={"User-Agent": "Z2YY-Agent-CLI"}
            )
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                if resp.status == 200:
                    use_http = True
        except Exception:
            use_http = False

        if use_http:
            try:
                payload = json.dumps({"tool": tool_name, "arguments": tool_args}).encode("utf-8")
                headers = {"Content-Type": "application/json", "User-Agent": "Z2YY-Agent-CLI"}
                active_user = resolve_agent_user(tool_args)
                if active_user:
                    headers["Authorization"] = f"Bearer {active_user['username']}"
                req = urllib.request.Request(
                    "http://127.0.0.1:5000/api/agent/execute",
                    data=payload,
                    headers=headers
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    output = resp.read().decode("utf-8")
                    if tool_name == "z2yy_login":
                        try:
                            parsed_out = json.loads(output)
                            if parsed_out.get("success") and parsed_out.get("result", {}).get("user"):
                                save_agent_session(parsed_out["result"]["user"], persist=bool(tool_args.get("persist_session", True)))
                        except Exception:
                            pass
                    elif tool_name == "z2yy_logout":
                        clear_agent_session()
                    print(output)
                    sys.exit(0)
            except urllib.error.HTTPError as he:
                print(he.read().decode("utf-8"))
                sys.exit(1)
            except Exception as ex:
                logging.warning(f"HTTP forward failed ({ex}), falling back to direct in-process execution.")

        # In-process execution fallback
        result = execute_tool(tool_name, tool_args)
        if tool_name == "z2yy_login" and result.get("success") and result.get("result", {}).get("user"):
            save_agent_session(result["result"]["user"], persist=bool(tool_args.get("persist_session", True)))
        elif tool_name == "z2yy_logout":
            clear_agent_session()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("success") else 1)

    else:
        print(f"Error: Unknown agent command '{cmd}'")
        sys.exit(1)


if __name__ == '__main__':
    run_cli(sys.argv[1:])
