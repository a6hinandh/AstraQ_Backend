from enum import Enum
import os
import re
from typing import List, Dict, Optional

class Mode(str, Enum):
    KG = "kg"
    RAG = "rag"
    BOTH = "both"
    CHAT = "chat"


# ---------------- GEMINI USAGE POLICY ----------------

_LISTING_PATTERNS = re.compile(
    r"\b(which\s+(products?|data|satellites?)|"
    r"what\s+(products?|data|satellites?)|"
    r"list\s+(all\s+|the\s+)?(products?|data|satellites?)|"
    r"where\s+(is|are))\b",
    re.IGNORECASE,
)

_EXPLANATION_PATTERNS = re.compile(
    r"\b(explain|describe|tell\s+me\s+about|how\s+(does|do|is)|"
    r"why\s+(does|do|is)|what\s+is\s+the\s+difference|"
    r"compare|contrast|summarize|overview\s+of)\b",
    re.IGNORECASE,
)

# Combined: queries that have BOTH listing intent AND explanation intent
# e.g., "what products are connected to INSAT-3D and how is SST generated?"
_LISTING_AND_EXPLANATION_RE = re.compile(
    r"\b(which|what)\s+(products?|data|satellites?).*\b(how|why|explain|generated|retrieved|process|algorithm)\b",
    re.IGNORECASE,
)


def needs_gemini(question: str) -> bool:
    """
    Determine whether a question requires Gemini for synthesis/explanation.

    Returns False for deterministic paths (greetings, glossary, memory, clean KG listings).
    Returns True for explanation, synthesis, fusion, and open-ended questions.
    """
    q = question.lower().strip()

    # Deterministic paths — no Gemini
    if is_greeting(q):
        return False
    if is_memory_write(q) or is_memory_recall(q):
        return False

    # Pure listing questions — KG can answer deterministically
    if _LISTING_PATTERNS.search(q) and not _EXPLANATION_PATTERNS.search(q):
        return False

    # Explanation/synthesis — needs Gemini
    if _EXPLANATION_PATTERNS.search(q):
        return True

    # Default: needs Gemini for open-ended questions
    return True

def _is_kg_enabled() -> bool:
    """Check ENABLE_KG env var. Treats false/0/no/off as disabled."""
    val = os.getenv("ENABLE_KG", "true").strip().lower()
    return val in ("true", "1", "yes", "on")


# ---------------- GREETING / SMALL-TALK DETECTION ----------------

def _normalize_repeated_letters(text: str) -> str:
    """Collapse trailing repeated letters: heyyy -> hey, hiiii -> hi, yoo -> yo.
    Only normalizes if the result is a known greeting word, to avoid
    collapsing legitimate double letters like 'll' in 'rainfall'."""
    _KNOWN_GREETINGS = {
        "hi", "hey", "yo", "sup", "hola", "bye", "ok", "cool", "great",
        "nice", "awesome", "perfect", "sure", "hello", "howdy", "namaste",
    }
    collapsed = re.sub(r"(.)\1+$", r"\1", text)
    if collapsed in _KNOWN_GREETINGS:
        return collapsed
    return text


_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|howdy|good\s*(morning|afternoon|evening|day)|"
    r"what'?s\s*up|sup|yo+|hola|namaste|how\s*are\s*you|how\s*it\s*going|"
    r"good\s*evening|good\s*night|bye|thanks|thank\s*you|ok|okay|sure|"
    r"got\s*it|cool|great|nice|perfect|awesome|"
    r"who\s+(?:are|r)\s+(?:you|u)|"
    r"what\s+can\s+(?:you|u)\s+help\s+me\s+with|"
    r"what\s+do\s+(?:you|u)\s+do|"
    r"how\s+can\s+(?:you|u)\s+help|"
    r"what\s+are\s+you)\s*[!.?]?\s*$",
    re.IGNORECASE,
)

# Prefix version for stripping leading greetings from mixed messages
_GREETING_PREFIX_RE = re.compile(
    r"^(hi+|hello+|hey+|howdy|yo+|sup|hola|namaste|"
    r"good\s*(morning|afternoon|evening|day)|"
    r"what'?s\s*up|how\s*are\s*you|how\s*it\s*going|"
    r"thanks|thank\s*you|bye|ok|okay|sure|cool|great|nice|perfect|awesome|"
    r"who\s+(?:are|r)\s+(?:you|u)|"
    r"what\s+can\s+(?:you|u)\s+help\s+me\s+with|"
    r"what\s+do\s+(?:you|u)\s+do|"
    r"how\s+can\s+(?:you|u)\s+help|"
    r"what\s+are\s+you)"
    r"[\s,;!?.]*",
    re.IGNORECASE,
)


def is_greeting(message: str) -> bool:
    normalized = _normalize_repeated_letters(message.strip())
    return bool(_GREETING_RE.match(normalized))


def is_standalone_greeting(question: str) -> bool:
    """Check if the entire message is a greeting/small-talk (after normalization)."""
    normalized = _normalize_repeated_letters(question.lower().strip())
    return bool(_GREETING_RE.match(normalized))


def strip_leading_greeting(question: str) -> str:
    """Remove leading greeting from question, return remaining domain content."""
    normalized = _normalize_repeated_letters(question.lower().strip())
    result = _GREETING_PREFIX_RE.sub("", normalized, count=1).strip()
    return result if result else question


def handle_greeting(message: str) -> str:
    q = _normalize_repeated_letters(message.lower().strip())
    if any(w in q for w in ("bye", "goodbye", "see you")):
        return "Goodbye! Feel free to come back anytime."
    if any(w in q for w in ("thanks", "thank you", "thx")):
        return "You're welcome! Let me know if you have any questions about MOSDAC data."
    if any(w in q for w in ("good morning", "good afternoon", "good evening")):
        return "Hello! How can I help you today? I can answer questions about MOSDAC satellite data products."
    if any(w in q for w in ("how are you", "how's it going", "what's up")):
        return "I'm doing well, thanks! I'm here to help with any questions about MOSDAC satellite data."
    if "who are you" in q or "who r u" in q or "what are you" in q:
        return "I'm Astra-Q, your satellite data assistant. I can help with MOSDAC data products, INSAT-3D, SST, rainfall, and more."
    if "what can you help" in q or "how can you help" in q or "what do you do" in q:
        return "I can help with MOSDAC satellite data questions. Ask me about INSAT-3D, SST, rainfall, ocean data, UTH, AMV, or any satellite product."
    return "Hey! I'm Astra-Q. Ask me about MOSDAC satellite products, INSAT-3D, SST, rainfall, UTH, AMV, or anything from your current chat."


# ---------------- MEMORY OPERATIONS ----------------

_MEMORY_WRITE_RE = re.compile(
    r"^(remember\s+(?:that\s+|this\s*:\s*|please\s+)?|"
    r"note\s+(?:that\s+|down\s+(?:that\s+)?)?|"
    r"save\s+(?:this\s*:\s*|that\s+)|"
    r"my\s+.+\s+is\s+)",
    re.IGNORECASE,
)


def is_memory_write(message: str) -> bool:
    return bool(_MEMORY_WRITE_RE.match(message.strip()))


def handle_memory_write(message: str) -> str:
    # Extract what the user wants remembered
    content = _MEMORY_WRITE_RE.sub("", message, count=1).strip().rstrip(".")
    if content:
        return f"Got it! I'll remember that: {content}."
    return "Got it! I've noted that down."


_MEMORY_RECALL_RE = re.compile(
    r"(what\s+(?:is|was|did|do)\s+(?:my|me|you)|"
    r"do\s+you\s+remember\s+(?:my|me|that|this|the|when|what)|"
    r"what\s+did\s+(?:i|you)\s+(?:say|ask|tell|mention)|"
    r"(?:what|which)\s+\w*\s*did\s+(?:i|you)\s+ask\s+(?:you\s+)?to\s+remember|"
    r"(?:what|which|where)\s+(?:is|was)\s+my\s+(?:test\s+)?keyword|"
    r"recall|what\s+have\s+i\s+told\s+you)",
    re.IGNORECASE,
)


def is_memory_recall(message: str) -> bool:
    return bool(_MEMORY_RECALL_RE.search(message))


def _extract_remembered_value(message: str) -> Optional[str]:
    """Extract the remembered value from a memory-write message.

    Returns:
        A (label, value) tuple or just the value string, or None.
    """
    # "remember that my name is astraq" → label="name", value="astraq"
    # "remember that my test keyword is ASTRA-42" → label="test keyword", value="ASTRA-42"
    m = re.search(
        r"remember\s+(?:that\s+)?my\s+(.+?)\s+is\s+(.+)",
        message, re.IGNORECASE,
    )
    if m:
        return (m.group(1).strip(), m.group(2).strip().rstrip("."))

    # "remember that the term is ocean_tide" → label="term", value="ocean_tide"
    # "remember that the deadline is Friday" → label="deadline", value="Friday"
    m = re.search(
        r"remember\s+that\s+(?:the\s+)?(.+?)\s+is\s+(.+)",
        message, re.IGNORECASE,
    )
    if m:
        return (m.group(1).strip(), m.group(2).strip().rstrip("."))

    # "remember this: something important" → value="something important"
    m = re.search(r"remember\s+this:\s*(.+)", message, re.IGNORECASE)
    if m:
        return (None, m.group(1).strip().rstrip("."))

    # "note that the deadline is Friday" → label="deadline", value="Friday"
    m = re.search(r"note\s+that\s+(?:the\s+)?(.+?)\s+is\s+(.+)", message, re.IGNORECASE)
    if m:
        return (m.group(1).strip(), m.group(2).strip().rstrip("."))

    # "my name is astraq" → label="name", value="astraq"
    m = re.search(r"my\s+(.+?)\s+is\s+(.+)", message, re.IGNORECASE)
    if m:
        return (m.group(1).strip(), m.group(2).strip().rstrip("."))

    return None


def handle_memory_recall(message: str, history: List[Dict]) -> Optional[str]:
    """Scan recent history for the most recent memory-WRITE message and return its value."""
    if not history:
        return None

    # If the message itself is a memory write (not a recall), don't process it
    if is_memory_write(message):
        return None

    # Determine if the recall is label-aware
    label = None
    # "which term did i ask you to remember" → label="term"
    m = re.search(r"(?:which|what)\s+(.+?)\s+(?:did|do)\s+(?:i|you)\s+.*remember", message, re.IGNORECASE)
    if m:
        label = m.group(1).strip().lower()
    # "what is my test keyword" → label="test keyword"
    if not label:
        m = re.search(r"(?:what|which)\s+(?:is|was)\s+my\s+(.+)", message, re.IGNORECASE)
        if m:
            label = m.group(1).strip().lower()

    # Scan history in reverse for the most recent memory-write message
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        # Skip messages that are themselves recall questions
        if is_memory_recall(content):
            continue
        # Only consider messages that are actual memory writes
        if not is_memory_write(content):
            continue
        # Extract the remembered value
        result = _extract_remembered_value(content)
        if result is None:
            continue
        if isinstance(result, tuple):
            msg_label, value = result
        else:
            msg_label, value = None, result
        # If the recall specifies a label, check if it matches
        if label and msg_label and label not in msg_label.lower() and msg_label.lower() not in label:
            continue
        # Format a clear, user-friendly response
        if msg_label:
            return f'You asked me to remember the {msg_label} "{value}".'
        return f'You asked me to remember "{value}".'

    # No stored memory found
    if re.search(r"(?:what|which)\s+(?:is|was)\s+my\s+(?:test\s+)?keyword", message, re.IGNORECASE):
        return "I don't have any stored keyword from our conversation. You can tell me to remember something by saying 'remember that my keyword is ...'."

    return None


def is_memory_intent(message: str) -> bool:
    """Check if a message is a memory-related intent (write or recall)."""
    return is_memory_write(message) or is_memory_recall(message)


def is_domain_followup(question: str, history: list) -> bool:
    """Check if the current question is a follow-up to a domain/technical discussion."""
    if not history:
        return False
    if is_memory_intent(question) or is_greeting(question):
        return False
    if _mentions_entity(question):
        return True
    for msg in history[-4:]:
        if _mentions_entity(msg.get("content", "")):
            return True
    return False


# ---------------- ENTITY DETECTION ----------------

_SATELLITE_NAMES = (
    "insat-3d", "insat-3a", "insat-3b", "insat-3dadr", "insat",
    "oceansat-3", "oceansat-2", "oceansat",
    "scatsat-1", "scatsat",
    "cartosat-1", "cartosat-2", "cartosat-3", "cartosat",
    "risat-1", "risat",
    "resourcesat-1", "resourcesat-2", "resourcesat",
    "megha-tropiques", "megha",
    "saral", "alTIKA",
    "nagos-1", "nagos",
    "gsat-31", "gsat",
    "hylas-4", "hylas",
)

_PRODUCT_KEYWORDS = (
    "sst", "sea surface temperature", "rainfall", "rain",
    "ocean", "wind", "chlorophyll", "ndvi", "vegetation",
    "cloud", "moisture", "temperature", "humidity",
    "precipitation", "snow", "ice", "flood",
)


def _mentions_entity(q: str) -> bool:
    """Check if the question mentions a specific satellite or product type."""
    q_lower = q.lower()
    for name in _SATELLITE_NAMES:
        if name in q_lower:
            return True
    for kw in _PRODUCT_KEYWORDS:
        if kw in q_lower:
            return True
    return False


# ---------------- MAIN ROUTING ----------------

def decide_mode(question: str) -> Mode:
    """
    Route a question to the appropriate mode:
    - CHAT: greetings, memory (no Gemini, no KG/RAG)
    - KG: pure listing/retrieval questions (Gemini only if KG fails)
    - RAG: general knowledge questions (Gemini synthesis)
    - BOTH: entity-specific questions needing KG relationships + RAG details
    """
    q = question.lower().strip()

    # Normalize repeated letters for greeting detection (heyy -> hey, hiiii -> hi)
    q_normalized = _normalize_repeated_letters(q)

    # 1) Standalone greetings / small talk -> chat (no Gemini)
    if is_greeting(q_normalized):
        return Mode.CHAT

    # 2) Mixed greeting + domain: strip greeting, route remaining content
    remaining = strip_leading_greeting(q_normalized)
    if remaining != q_normalized and remaining:
        return decide_mode(remaining)

    # 3) Explicit memory write -> chat (no Gemini)
    if is_memory_write(q):
        return Mode.CHAT

    # 4) Memory recall from history -> chat (no Gemini)
    if is_memory_recall(q):
        return Mode.CHAT

    # 5) Combined listing + explanation -> BOTH (KG for products + RAG for explanation)
    if _LISTING_AND_EXPLANATION_RE.search(q):
        desired = Mode.BOTH

    # 6) Pure listing/retrieval -> KG (deterministic, no Gemini if clean answer)
    elif _LISTING_PATTERNS.search(q):
        desired = Mode.KG

    # 7) Explanation/synthesis about specific entity -> BOTH (KG + RAG + Gemini)
    elif _EXPLANATION_PATTERNS.search(q):
        # "explain" / "describe" / "tell me about" need both KG relationships + RAG details
        # "how does" / "why" are pure explanation -> RAG only
        if any(phrase in q for phrase in ["explain", "describe", "tell me about"]):
            if _mentions_entity(q):
                desired = Mode.BOTH
            else:
                desired = Mode.RAG
        else:
            # "how does", "why", "compare", etc. -> RAG for synthesis
            desired = Mode.RAG

    # 8) "what is / how does / why" -> entity-specific = BOTH, else RAG
    elif any(phrase in q for phrase in ["what is", "how does", "why"]):
        if _mentions_entity(q):
            desired = Mode.BOTH
        else:
            desired = Mode.RAG

    # 9) Default: BOTH for anything else domain-related
    else:
        desired = Mode.BOTH

    # When KG is disabled, fall back to RAG for any mode that would use KG
    if not _is_kg_enabled() and desired in (Mode.KG, Mode.BOTH):
        return Mode.RAG

    return desired
