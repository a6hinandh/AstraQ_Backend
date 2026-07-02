import os
import json
import base64
import logging
from typing import List, Dict, Optional

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore import Client, Query, Increment, SERVER_TIMESTAMP

logger = logging.getLogger(__name__)

_db: Optional[Client] = None

THREAD_COLLECTION = "threads"


def _load_firebase_credentials() -> credentials.Certificate:
    """
    Load Firebase Admin credentials using this priority order:
    1. FIREBASE_SERVICE_ACCOUNT_B64  — base64-encoded JSON (best for deployment)
    2. FIREBASE_SERVICE_ACCOUNT_JSON — raw JSON string from env
    3. GOOGLE_APPLICATION_CREDENTIALS — local file path (best for local dev)
    """

    # 1) Base64-encoded service account JSON
    b64_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_B64")
    if b64_env:
        try:
            decoded = base64.b64decode(b64_env)
            service_account_info = json.loads(decoded)
            logger.info("Firebase credentials loaded from FIREBASE_SERVICE_ACCOUNT_B64")
            return credentials.Certificate(service_account_info)
        except Exception as e:
            raise RuntimeError(
                "Failed to initialize Firebase from FIREBASE_SERVICE_ACCOUNT_B64: "
                f"{type(e).__name__}. Ensure the env var contains a valid base64-encoded "
                "service account JSON."
            ) from e

    # 2) Raw JSON string service account
    json_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    if json_env:
        try:
            service_account_info = json.loads(json_env)
            logger.info("Firebase credentials loaded from FIREBASE_SERVICE_ACCOUNT_JSON")
            return credentials.Certificate(service_account_info)
        except Exception as e:
            raise RuntimeError(
                "Failed to initialize Firebase from FIREBASE_SERVICE_ACCOUNT_JSON: "
                f"{type(e).__name__}. Ensure the env var contains valid JSON."
            ) from e

    # 3) File path via GOOGLE_APPLICATION_CREDENTIALS
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if cred_path:
        if not os.path.isfile(cred_path):
            raise RuntimeError(
                f"GOOGLE_APPLICATION_CREDENTIALS file not found: {cred_path}"
            )
        try:
            logger.info("Firebase credentials loaded from file: %s", cred_path)
            return credentials.Certificate(cred_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize Firebase from {cred_path}: {type(e).__name__}"
            ) from e

    raise RuntimeError(
        "No Firebase credentials found. Set one of: "
        "FIREBASE_SERVICE_ACCOUNT_B64, FIREBASE_SERVICE_ACCOUNT_JSON, "
        "or GOOGLE_APPLICATION_CREDENTIALS."
    )


def init_firebase() -> Client:

    global _db

    if firebase_admin._apps:
        _db = firestore.client()
        return _db

    cred = _load_firebase_credentials()
    firebase_admin.initialize_app(cred)
    _db = firestore.client()
    return _db


def get_db() -> Client:

    global _db
    if _db is None:
        return init_firebase()
    return _db


# ---------------- MESSAGE HELPERS ----------------

def append_message(user_id: str, thread_id: str, role: str, content: str) -> None:
    """
    Append a single message document under:
    users/{userId}/threads/{threadId}/messages/{messageId}
    """
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
        .collection("messages")
    )

    col_ref.add(
        {
            "role": role,
            "content": content,
            "timestamp": SERVER_TIMESTAMP,
        }
    )


def get_history(user_id: str, thread_id: str) -> List[Dict]:
    """
    Return all messages for a given user/thread, ordered by timestamp ascending.
    Each item: {"id", "role", "content", "timestamp"}.
    """
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
        .collection("messages")
    )

    docs = col_ref.order_by("timestamp").stream()

    history: List[Dict] = []
    for d in docs:
        history.append(
            {
                "id": d.id,
                "role": d.get("role"),
                "content": d.get("content"),
                "timestamp": d.get("timestamp"),
            }
        )
    return history


# ---------------- THREAD METADATA HELPERS ----------------

def _generate_title(content: str) -> str:
    """Generate a deterministic title from the first user message."""
    text = (content or "").strip()
    if not text:
        return "New chat"
    # Trim to ~50 chars, break at word boundary
    if len(text) <= 50:
        return text
    trimmed = text[:50]
    last_space = trimmed.rfind(" ")
    if last_space > 20:
        return trimmed[:last_space]
    return trimmed


def create_or_update_thread(
    user_id: str,
    thread_id: str,
    user_message: str,
    assistant_message: Optional[str] = None,
    increment_by: int = 1,
) -> None:
    """
    Create or update thread metadata at:
    users/{userId}/threads/{threadId}

    Fields:
    - title: from first user message (set once, not overwritten)
    - created_at: set on first write
    - updated_at: refreshed on every write
    - last_message: most recent user or assistant message
    - message_count: total message documents (user + assistant)
    """
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )

    snap = doc_ref.get()
    now = SERVER_TIMESTAMP

    if snap.exists:
        last_msg = assistant_message or user_message
        doc_ref.update(
            {
                "last_message": last_msg,
                "updated_at": now,
                "message_count": Increment(increment_by),
            }
        )
    else:
        title = _generate_title(user_message)
        last_msg = assistant_message or user_message
        doc_ref.set(
            {
                "title": title,
                "created_at": now,
                "updated_at": now,
                "last_message": last_msg,
                "message_count": increment_by,
            }
        )


def list_threads(user_id: str) -> List[Dict]:
    """
    Return all threads for a user, ordered by updated_at descending.
    Each item: {"thread_id", "title", "created_at", "updated_at", "last_message", "message_count"}.
    """
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
    )

    docs = col_ref.order_by("updated_at", direction=Query.DESCENDING).stream()

    threads: List[Dict] = []
    for d in docs:
        data = d.to_dict()
        threads.append(
            {
                "thread_id": d.id,
                "title": data.get("title", "New chat"),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "last_message": data.get("last_message", ""),
                "message_count": data.get("message_count", 0),
            }
        )
    return threads


def get_thread(user_id: str, thread_id: str) -> Optional[Dict]:
    """
    Return thread metadata, or None if not found.
    """
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )

    snap = doc_ref.get()
    if not snap.exists:
        return None

    data = snap.to_dict()
    return {
        "thread_id": snap.id,
        "title": data.get("title", "New chat"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "last_message": data.get("last_message", ""),
        "message_count": data.get("message_count", 0),
    }


# Firestore structure (new — threads):
#
# users/{userId}/threads/{threadId}
#   - title: string (from first user message)
#   - created_at: timestamp
#   - updated_at: timestamp
#   - last_message: string
#   - message_count: number
#
# users/{userId}/threads/{threadId}/messages/{messageId}
#   - role: "user" | "assistant"
#   - content: string
#   - timestamp: timestamp
#
# Old data in users/{userId}/conversations/ remains untouched.
