import os
import logging
from typing import Annotated

import firebase_admin
from firebase_admin import auth
from fastapi import Depends, Header, HTTPException

logger = logging.getLogger(__name__)


def _is_auth_required() -> bool:
    val = os.getenv("AUTH_REQUIRED", "true").strip().lower()
    return val in ("true", "1", "yes", "on")


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0] != "Bearer":
        raise HTTPException(status_code=401, detail="Malformed Authorization header, expected 'Bearer <token>'")
    token = parts[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty Bearer token")
    return token


async def verify_firebase_token(authorization: str | None = Header(None)) -> str:
    """FastAPI dependency that verifies a Firebase ID token and returns the UID."""
    token = _extract_bearer_token(authorization)
    try:
        decoded = auth.verify_id_token(token, check_revoked=True)
    except auth.ExpiredIdTokenError:
        raise HTTPException(status_code=401, detail="Firebase token has expired")
    except auth.InvalidIdTokenError:
        raise HTTPException(status_code=401, detail="Invalid Firebase token")
    except auth.RevokedIdTokenError:
        raise HTTPException(status_code=401, detail="Firebase token has been revoked")
    except Exception:
        raise HTTPException(status_code=401, detail="Failed to verify Firebase token")

    uid = decoded.get("uid")
    if not uid:
        raise HTTPException(status_code=401, detail="Token missing uid claim")

    logger.info("Firebase UID verified: provider=%s", decoded.get("firebase", {}).get("sign_in_provider", "unknown"))
    return uid


def get_user_id(
    auth_required: bool,
    firebase_uid: str | None,
    request_user_id: str | None,
) -> str:
    """Resolve user_id based on AUTH_REQUIRED mode."""
    if auth_required:
        if not firebase_uid:
            raise HTTPException(status_code=401, detail="Authentication required")
        return firebase_uid
    return request_user_id or "anonymous"
