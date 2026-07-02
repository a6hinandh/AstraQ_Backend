import os
import re
import logging

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, field_validator
from typing import List, Literal, Optional, Any

from rag_pipeline.retrieve import run_rag_pipeline
from backend.api.router_logic import (
    decide_mode, Mode, needs_gemini,
    is_greeting, is_standalone_greeting, strip_leading_greeting,
    is_memory_write, is_memory_recall,
    is_memory_intent, is_domain_followup,
    handle_greeting, handle_memory_write, handle_memory_recall,
)
from backend.api.glossary import lookup_glossary
from backend.answer_cache import get_cached_answer, set_cached_answer
from backend.session.firebase_session import (
    append_message,
    get_history,
    create_or_update_thread,
    list_threads,
)
from backend.auth.firebase_auth import verify_firebase_token, get_user_id, _is_auth_required
from backend.rate_limit import check_rate_limit, get_rate_limit_headers

logger = logging.getLogger(__name__)
router = APIRouter()

_enable_kg = os.getenv("ENABLE_KG", "true").strip().lower() in ("true", "1", "yes", "on")
_auth_required = _is_auth_required()

if not _enable_kg:
    logger.warning("ENABLE_KG is disabled — KG queries will be handled by RAG only.")
if _auth_required:
    logger.info("AUTH_REQUIRED is enabled — Firebase Bearer token is required.")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: Optional[str] = None
    thread_id: Optional[str] = None
    message: str
    history: List[ChatMessage] = []

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Message must not be empty")
        if len(v) > 4000:
            raise ValueError("Message too long (max 4000 characters)")
        return v

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if len(v) > 100:
            raise ValueError("thread_id too long (max 100 characters)")
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError("thread_id contains invalid characters (use only letters, numbers, underscore, hyphen)")
        return v


class Source(BaseModel):
    source: str
    content_preview: str
    page: Optional[int] = None
    cypher: Optional[str] = None
    rows: Optional[Any] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    mode: Mode
    error: Optional[str] = None
    gemini_used: bool = False
    cache_hit: bool = False
    kg_status: Optional[str] = None
    kg_records_count: Optional[int] = None
    kg_filtered_count: Optional[int] = None


class HistoryItem(BaseModel):
    role: str
    content: str
    timestamp: Optional[Any] = None


class ThreadItem(BaseModel):
    thread_id: str
    title: str
    created_at: Optional[Any] = None
    updated_at: Optional[Any] = None
    last_message: str
    message_count: int


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    firebase_uid: Optional[str] = Depends(verify_firebase_token if _auth_required else None),
) -> ChatResponse:
    # Rate limit: per UID when authenticated, per IP otherwise
    rate_key = firebase_uid if firebase_uid else (request.client.host if request.client else "unknown")
    check_rate_limit(rate_key)

    # 1) Derive IDs with defaults
    user_id = get_user_id(_auth_required, firebase_uid, payload.user_id)
    thread_id = payload.thread_id or "default"

    # 2) Decide mode on current message (before saving, for deterministic paths)
    mode = decide_mode(payload.message)

    # --- NO-GEMINI PATH: Greetings / memory ---
    if mode == Mode.CHAT:
        append_message(user_id, thread_id, "user", payload.message)

        if is_greeting(payload.message):
            answer = handle_greeting(payload.message)
        elif is_memory_write(payload.message):
            answer = handle_memory_write(payload.message)
        elif is_memory_recall(payload.message):
            stored_history = get_history(user_id, thread_id)
            answer = handle_memory_recall(payload.message, stored_history) or (
                "I don't have any relevant information from our conversation. "
                "You can ask me about MOSDAC satellite data, or tell me to remember something."
            )
        else:
            answer = "I'm not sure how to respond to that. I can help with MOSDAC satellite data questions, or you can ask me to remember something."

        append_message(user_id, thread_id, "assistant", answer)
        create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)
        return ChatResponse(
            answer=answer,
            sources=[],
            mode=mode,
            gemini_used=False,
            cache_hit=False,
            kg_status="disabled",
            kg_records_count=0,
            kg_filtered_count=0,
        )

    # --- NO-GEMINI PATH: Glossary lookup ---
    glossary_match = lookup_glossary(payload.message)
    if glossary_match:
        term, glossary_answer = glossary_match

        # Check cache
        cache_key_msg = f"glossary:{term}"
        cached = get_cached_answer(cache_key_msg, "glossary")
        if cached:
            append_message(user_id, thread_id, "user", payload.message)
            append_message(user_id, thread_id, "assistant", cached["answer"])
            create_or_update_thread(user_id, thread_id, payload.message, cached["answer"], increment_by=2)
            return ChatResponse(
                answer=cached["answer"],
                sources=[],
                mode=Mode.CHAT,
                gemini_used=False,
                cache_hit=True,
                kg_status="disabled",
                kg_records_count=0,
                kg_filtered_count=0,
            )

        append_message(user_id, thread_id, "user", payload.message)
        append_message(user_id, thread_id, "assistant", glossary_answer)
        create_or_update_thread(user_id, thread_id, payload.message, glossary_answer, increment_by=2)

        # Cache the glossary answer
        set_cached_answer(cache_key_msg, "glossary", {"answer": glossary_answer})

        return ChatResponse(
            answer=glossary_answer,
            sources=[],
            mode=Mode.CHAT,
            gemini_used=False,
            cache_hit=False,
            kg_status="disabled",
            kg_records_count=0,
            kg_filtered_count=0,
        )

    # --- NO-GEMINI PATH: KG-only listing questions ---
    # For pure listing questions, try KG first and return without Gemini if possible
    if mode == Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)

        kg_result = None
        kg_status = "disabled"
        kg_error = None
        kg_records_count = 0
        kg_filtered_count = 0

        try:
            from kg_pipeline.kg_nl_demo import ask_kg
            stored_history = get_history(user_id, thread_id)
            kg_result = ask_kg(payload.message, history=stored_history)
            kg_status = kg_result.get("status", "ok")
            kg_rows = kg_result.get("rows", [])
            if isinstance(kg_rows, list):
                kg_records_count = len(kg_rows)
            elif kg_rows:
                kg_records_count = 1
            kg_filtered_count = kg_result.get("filtered_count", kg_records_count)
        except ImportError as e:
            logger.warning("KG pipeline import failed: %s", e)
            kg_status = "connection_error"
            kg_error = "kg_connection_error"
        except Exception as e:
            logger.warning("KG pipeline failed: %s", e)
            kg_status = "connection_error"
            kg_error = "kg_connection_error"

        # If KG returned a clean answer, return it deterministically (no Gemini)
        if kg_result and kg_records_count > 0 and kg_result.get("answer"):
            answer = kg_result["answer"]
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)

            return ChatResponse(
                answer=answer,
                sources=[
                    Source(
                        source="Knowledge Graph",
                        content_preview=f"Filtered results: {kg_filtered_count} records related to your query.",
                        cypher=kg_result.get("cypher"),
                        rows=kg_filtered_count,
                    )
                ],
                mode=Mode.KG,
                gemini_used=False,
                cache_hit=False,
                kg_status=kg_status,
                kg_records_count=kg_records_count,
                kg_filtered_count=kg_filtered_count,
            )

        # KG failed or no records — if this is a listing question, don't call Gemini
        # Just return a fallback answer
        if not needs_gemini(payload.message):
            answer = "I couldn't find relevant information for your question in the knowledge graph. Please try rephrasing or ask about a specific satellite or product."
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)
            return ChatResponse(
                answer=answer,
                sources=[],
                mode=Mode.KG,
                error=kg_error or "no_results",
                gemini_used=False,
                cache_hit=False,
                kg_status=kg_status,
                kg_records_count=0,
                kg_filtered_count=0,
            )

        # Fall through to Gemini RAG for explanation questions

    # --- GEMINI PATH: RAG / BOTH ---
    # Check cache first
    cached = get_cached_answer(payload.message, mode.value)
    if cached:
        append_message(user_id, thread_id, "user", payload.message)
        append_message(user_id, thread_id, "assistant", cached["answer"])
        create_or_update_thread(user_id, thread_id, payload.message, cached["answer"], increment_by=2)
        return ChatResponse(
            answer=cached["answer"],
            sources=[Source(**s) if isinstance(s, dict) else s for s in cached.get("sources", [])],
            mode=Mode(cached.get("mode", mode.value)),
            error=cached.get("error"),
            gemini_used=True,
            cache_hit=True,
            kg_status=cached.get("kg_status"),
            kg_records_count=cached.get("kg_records_count"),
            kg_filtered_count=cached.get("kg_filtered_count"),
        )

    # Load history for LLM context
    if not mode == Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)
    stored_history = get_history(user_id, thread_id)

    kg_result = None
    rag_result = None
    kg_status = "disabled"
    kg_error = None
    kg_records_count = 0
    kg_filtered_count = 0

    # Call KG if needed
    if mode in (Mode.KG, Mode.BOTH):
        try:
            from kg_pipeline.kg_nl_demo import ask_kg
            kg_result = ask_kg(payload.message, history=stored_history)
            kg_status = kg_result.get("status", "ok")
            kg_rows = kg_result.get("rows", [])
            if isinstance(kg_rows, list):
                kg_records_count = len(kg_rows)
            elif kg_rows:
                kg_records_count = 1
            kg_filtered_count = kg_result.get("filtered_count", kg_records_count)
        except ImportError as e:
            logger.warning("KG pipeline import failed: %s", e)
            kg_status = "connection_error"
            kg_error = "kg_connection_error"
            kg_result = None
        except Exception as e:
            logger.warning("KG pipeline failed: %s", e)
            kg_status = "connection_error"
            kg_error = "kg_connection_error"
            kg_result = None

    # Call Gemini RAG
    gemini_used = False
    if mode in (Mode.RAG, Mode.BOTH):
        try:
            rag_history = stored_history if is_domain_followup(payload.message, stored_history) else None
            rag_result = run_rag_pipeline(payload.message, history=rag_history)
            gemini_used = rag_result.get("error") != "gemini_quota_exhausted"
        except Exception as e:
            logger.error("RAG pipeline failed: %s", e)
            rag_result = {
                "answer": "An unexpected error occurred while processing your question. Please try again later.",
                "sources": [],
                "error": "rag_pipeline_error",
            }

    # --- Fusion logic ---

    # KG only - answer comes from KG
    if mode == Mode.KG and kg_result and kg_records_count > 0:
        answer = kg_result["answer"]
        if not answer:
            answer = "I found related information in the knowledge graph but could not form a clear answer."

        append_message(user_id, thread_id, "assistant", answer)
        create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)

        return ChatResponse(
            answer=answer,
            sources=[
                Source(
                    source="Knowledge Graph",
                    content_preview=f"Filtered results: {kg_filtered_count} records related to your query.",
                    cypher=kg_result.get("cypher"),
                    rows=kg_filtered_count,
                )
            ],
            mode=mode,
            gemini_used=False,
            cache_hit=False,
            kg_status=kg_status,
            kg_records_count=kg_records_count,
            kg_filtered_count=kg_filtered_count,
        )

    # KG failed -> RAG fallback
    if mode == Mode.KG and (not kg_result or kg_records_count == 0):
        if rag_result:
            answer = rag_result["answer"]
            rag_error = rag_result.get("error")
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)

            sources = [
                Source(
                    source=s.get("source", ""),
                    content_preview=s.get("content_preview", ""),
                    page=s.get("page"),
                )
                for s in rag_result.get("sources", [])
            ]

            # Cache the answer
            set_cached_answer(payload.message, mode.value, {
                "answer": answer,
                "sources": [s.model_dump() for s in sources],
                "mode": Mode.RAG.value,
                "error": rag_error,
                "kg_status": kg_status,
            })

            return ChatResponse(
                answer=answer,
                sources=sources,
                mode=Mode.RAG,
                error=kg_error or rag_error,
                gemini_used=gemini_used,
                cache_hit=False,
                kg_status=kg_status,
                kg_records_count=0,
                kg_filtered_count=0,
            )
        else:
            answer = "I couldn't find relevant information for your question. Please try rephrasing."
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)
            return ChatResponse(
                answer=answer,
                sources=[],
                mode=mode,
                error=kg_error or "no_results",
                gemini_used=False,
                cache_hit=False,
                kg_status=kg_status,
                kg_records_count=0,
                kg_filtered_count=0,
            )

    # RAG only
    if mode == Mode.RAG and rag_result:
        answer = rag_result["answer"]
        rag_error = rag_result.get("error")
        append_message(user_id, thread_id, "assistant", answer)
        create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)

        sources = [
            Source(
                source=s.get("source", ""),
                content_preview=s.get("content_preview", ""),
                page=s.get("page"),
            )
            for s in rag_result.get("sources", [])
        ]

        # Cache the answer
        set_cached_answer(payload.message, mode.value, {
            "answer": answer,
            "sources": [s.model_dump() for s in sources],
            "mode": mode.value,
            "error": rag_error,
            "kg_status": "disabled",
        })

        return ChatResponse(
            answer=answer,
            sources=sources,
            mode=mode,
            error=rag_error,
            gemini_used=gemini_used,
            cache_hit=False,
            kg_status="disabled",
            kg_records_count=0,
            kg_filtered_count=0,
        )

    # BOTH: KG + RAG
    kg_answer = ""
    kg_sources_list: List[Source] = []

    if kg_result and kg_records_count > 0:
        kg_answer = kg_result.get("answer", "")

        if kg_filtered_count > 0:
            kg_sources_list.append(
                Source(
                    source="Knowledge Graph",
                    content_preview=f"Entity relationships: {kg_filtered_count} relevant records found.",
                    cypher=kg_result.get("cypher"),
                    rows=kg_filtered_count,
                )
            )

    rag_text = ""
    rag_sources_list: List[Source] = []
    rag_error = None
    if rag_result:
        rag_text = rag_result.get("answer", "")
        rag_error = rag_result.get("error")
        rag_sources_list = [
            Source(
                source=s.get("source", ""),
                content_preview=s.get("content_preview", ""),
                page=s.get("page"),
            )
            for s in rag_result.get("sources", [])
        ]

    if kg_answer and rag_text:
        kg_lower = kg_answer.strip().lower()
        _kg_caveat_prefixes = (
            "the knowledge graph does not have",
            "the knowledge graph doesn't have",
        )
        if any(kg_lower.startswith(p) for p in _kg_caveat_prefixes):
            final_answer = rag_text
        else:
            final_answer = f"{rag_text}\n\n{kg_answer}"
    elif rag_text:
        final_answer = rag_text
    elif kg_answer:
        final_answer = kg_answer
    else:
        final_answer = "I couldn't find relevant information for your question. Please try rephrasing."
        kg_error = kg_error or "no_results"

    if kg_records_count > 0 and rag_result:
        final_mode = Mode.BOTH
    elif kg_records_count > 0:
        final_mode = Mode.KG
    elif rag_result:
        final_mode = Mode.RAG
    else:
        final_mode = mode

    combined_error = kg_error
    if not combined_error and rag_error:
        combined_error = rag_error

    append_message(user_id, thread_id, "assistant", final_answer)
    create_or_update_thread(user_id, thread_id, payload.message, final_answer, increment_by=2)

    # Cache the answer
    all_sources = kg_sources_list + rag_sources_list
    set_cached_answer(payload.message, mode.value, {
        "answer": final_answer,
        "sources": [s.model_dump() for s in all_sources],
        "mode": final_mode.value,
        "error": combined_error,
        "kg_status": kg_status,
        "kg_records_count": kg_records_count,
        "kg_filtered_count": kg_filtered_count,
    })

    return ChatResponse(
        answer=final_answer,
        sources=all_sources,
        mode=final_mode,
        error=combined_error,
        gemini_used=gemini_used,
        cache_hit=False,
        kg_status=kg_status,
        kg_records_count=kg_records_count,
        kg_filtered_count=kg_filtered_count,
    )


@router.get("/thread/{thread_id}", response_model=List[HistoryItem])
async def get_thread_history(
    thread_id: str,
    firebase_uid: Optional[str] = Depends(verify_firebase_token if _auth_required else None),
) -> List[HistoryItem]:
    if not re.match(r"^[a-zA-Z0-9_-]+$", thread_id) or len(thread_id) > 100:
        return []
    resolved_user_id = get_user_id(_auth_required, firebase_uid, None)
    stored_history = get_history(resolved_user_id, thread_id)

    return [
        HistoryItem(
            role=item["role"],
            content=item["content"],
            timestamp=item.get("timestamp"),
        )
        for item in stored_history
    ]


@router.get("/threads", response_model=List[ThreadItem])
async def get_threads(
    firebase_uid: Optional[str] = Depends(verify_firebase_token if _auth_required else None),
) -> List[ThreadItem]:
    resolved_user_id = get_user_id(_auth_required, firebase_uid, None)
    threads = list_threads(resolved_user_id)

    return [
        ThreadItem(
            thread_id=t["thread_id"],
            title=t["title"],
            created_at=t.get("created_at"),
            updated_at=t.get("updated_at"),
            last_message=t["last_message"],
            message_count=t["message_count"],
        )
        for t in threads
    ]
