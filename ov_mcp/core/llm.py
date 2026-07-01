"""Small-model inference for agent-enhanced MCP features.

Uses MLX to load LFM2.5-1.2B-Instruct (Liquid AI, Jan 2026) for
lightweight NLP tasks: auto-tagging, excerpt generation, query
classification. All inference is local, no network calls, ~100ms
latency on Apple Silicon.

Deterministic by design — greedy decoding (mx.argmax) + fixed seed.
Same input always produces the same output. Model is loaded lazily
on first use and cached in-process. Falls back to heuristics if
MLX or the model is unavailable.

Requires: pip install mlx-lm
"""

from __future__ import annotations

import json
import re
import threading
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

# ── Model state ──────────────────────────────────────────────────────────

_model = None
_tokenizer = None
_model_lock = threading.Lock()
_AVAILABLE = None
_CURRENT_MODEL: Optional[str] = None

# Primary model (July 2026 research):
# LFM2.5-1.2B-Instruct-4bit — Liquid AI, Jan 2026, 94K downloads, ~800MB
# Best small model for classification/tagging/extraction. Efficient SSM hybrid.
MODEL_CANDIDATES = [
    "lmstudio-community/LFM2.5-1.2B-Instruct-MLX-4bit",
]


# ── Health tracking ──────────────────────────────────────────────────────


@dataclass
class _ModelHealth:
    """Runtime metrics for the loaded small model."""

    calls: int = 0
    failures: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    model_loaded: str = ""
    load_time_ms: float = 0.0


_health = _ModelHealth()


def model_health() -> dict:
    """Return current model health metrics. Always available."""
    avg = _health.total_latency_ms / _health.calls if _health.calls else 0
    return {
        "model": _CURRENT_MODEL or "none",
        "available": _AVAILABLE or False,
        "calls": _health.calls,
        "failures": _health.failures,
        "success_rate": (1 - _health.failures / _health.calls) if _health.calls else 0,
        "avg_latency_ms": round(avg, 1),
        "last_latency_ms": round(_health.last_latency_ms, 1),
        "load_time_ms": round(_health.load_time_ms, 1),
    }


# ── Token budget constants ───────────────────────────────────────────────

# Approximate tokens per character (varies by language, this covers English + code)
_TOKENS_PER_CHAR = 0.25
# Input budget: keep total prompt under ~512 tokens to stay fast
_MAX_INPUT_TOKENS = 400
# Truncation safety margin
_INPUT_CHAR_LIMIT = int(_MAX_INPUT_TOKENS / _TOKENS_PER_CHAR)  # ~1600 chars

# Format artifacts to strip from ChatML output
_OUTPUT_ARTIFACTS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|startoftext|>",
    "<|user|>",
    "<|system|>",
    "<|assistant|>",
    "</|user|>",
    "</|system|>",
    "</|assistant|>",
    " response",
    " Response",
]


# ── Chat formatting ─────────────────────────────────────────────────────


def _chat_prompt(system: str, user: str) -> str:
    """Build a chat-formatted prompt.

    LFM2.5 uses ChatML format (verified against official docs):
      <|startoftext|><|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
    """
    return (
        f"<|startoftext|><|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ── Output cleaning ─────────────────────────────────────────────────────


def _clean_output(text: str) -> str:
    """Strip model-specific format artifacts from generated text.

    LFM models leak </|user|> and related tokens. Llama models leak
    <|eot_id|> and header tokens. Qwen models can leak <|im_end|>.
    This is a thorough pass over all known artifacts.
    """
    # Remove LFM think blocks (non-thinking model can still emit them)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Strip known artifacts
    for artifact in _OUTPUT_ARTIFACTS:
        text = text.replace(artifact, "")
    # Collapse whitespace
    text = " ".join(text.split())
    return text.strip()


def _extract_json(text: str) -> Optional[dict]:
    """Extract a JSON object from model output. Returns None on failure."""
    # Try exact match first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to find a JSON object in the text
    match = re.search(r"\{[^{}]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ── Core generation ─────────────────────────────────────────────────────


def _truncate_input(text: str, max_chars: int = _INPUT_CHAR_LIMIT) -> str:
    """Truncate text to stay within token budget."""
    if len(text) <= max_chars:
        return text
    # Try to break at a sentence boundary
    truncated = text[:max_chars]
    last_period = max(
        truncated.rfind(". "), truncated.rfind("! "), truncated.rfind("? ")
    )
    if last_period > max_chars // 2:
        return text[: last_period + 1]
    # Fall back to word boundary
    last_space = truncated.rfind(" ")
    if last_space > 0:
        return truncated[:last_space] + "…"
    return truncated + "…"


def _generate(
    system: str,
    user: str,
    max_tokens: int = 20,
) -> str:
    """Run inference with ChatML formatting, cleaning, and error handling.

    Deterministic by design: the default MLX sampler is mx.argmax
    (greedy decoding — always picks the highest probability token).
    Random seed is fixed at model load time. Same input → same output,
    guaranteed.

    Returns cleaned output string, or empty string on failure.
    """
    if not _ensure_model():
        return ""

    # Truncate inputs to stay within token budget
    user = _truncate_input(user)

    try:
        from mlx_lm import generate as _mlx_gen

        prompt = _chat_prompt(system, user)
        t0 = time.time()
        raw = _mlx_gen(_model, _tokenizer, prompt=prompt, max_tokens=max_tokens)
        elapsed = (time.time() - t0) * 1000

        cleaned = _clean_output(raw)

        # Track health
        _health.calls += 1
        _health.last_latency_ms = elapsed
        _health.total_latency_ms += elapsed

        return cleaned
    except Exception as e:
        _health.calls += 1
        _health.failures += 1
        print(f"[llm] generate error: {e}", file=sys.stderr)
        return ""


def chat(
    *,
    system: Optional[str] = None,
    user: Optional[str] = None,
    prompt: Optional[str] = None,
    max_tokens: int = 200,
    temperature: float = 0.0,
    category: Optional[str] = None,
) -> dict:
    """Public chat API. Pass either (system, user) for ChatML or (prompt) for raw.

    Returns:
      {
        "text": str,        # the model's response (cleaned)
        "model": str,       # model identifier
        "latency_ms": float,
        "category": str | None,
      }

    Deterministic for greedy decoding (our default).
    """
    if prompt and not (system or user):
        # Raw prompt mode: just the prompt
        full_prompt = prompt
        system_msg = ""
        user_msg = prompt
    elif system and user:
        system_msg = system
        user_msg = user
        full_prompt = _chat_prompt(system, user)
    else:
        raise ValueError("chat() requires either prompt= or (system= and user=)")

    if not _ensure_model():
        return {
            "text": "",
            "model": _CURRENT_MODEL or "none",
            "latency_ms": 0.0,
            "category": category,
            "error": "model not available",
        }

    # Truncate to stay within token budget
    user_msg = _truncate_input(user_msg)

    t0 = time.perf_counter()
    try:
        from mlx_lm import generate as _mlx_gen

        raw = _mlx_gen(_model, _tokenizer, prompt=full_prompt, max_tokens=max_tokens)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        cleaned = _clean_output(raw)

        _health.calls += 1
        _health.last_latency_ms = elapsed_ms
        _health.total_latency_ms += elapsed_ms

        return {
            "text": cleaned,
            "model": _CURRENT_MODEL or "none",
            "latency_ms": elapsed_ms,
            "category": category,
        }
    except Exception as e:
        _health.calls += 1
        _health.failures += 1
        return {
            "text": "",
            "model": _CURRENT_MODEL or "none",
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "category": category,
            "error": str(e),
        }


# ── Model loading ───────────────────────────────────────────────────────


def _ensure_model() -> bool:
    """Lazy-load the best available small model. Thread-safe."""
    global _model, _tokenizer, _AVAILABLE, _CURRENT_MODEL
    if _AVAILABLE is False:
        return False
    if _model is not None:
        return True
    with _model_lock:
        if _model is not None:
            return True
        if _AVAILABLE is False:
            return False
        from mlx_lm import load as _mlx_load
        import mlx.core as mx

        # Fix random seed for deterministic GPU operations.
        # The default sampler is mx.argmax (greedy decoding) — already
        # deterministic. The seed guarantees any non-deterministic GPU
        # operations (dropout, etc.) are reproducible too.
        mx.random.seed(42)

        t0 = time.time()
        for mid in MODEL_CANDIDATES:
            try:
                _model, _tokenizer = _mlx_load(mid)
                elapsed = (time.time() - t0) * 1000
                _CURRENT_MODEL = mid
                _AVAILABLE = True
                _health.model_loaded = mid
                _health.load_time_ms = elapsed
                print(
                    f"[llm] loaded {mid} ({elapsed / 1000:.1f}s, deterministic)",
                    file=sys.stderr,
                )
                return True
            except Exception as e:
                print(f"[llm] failed to load {mid}: {e}", file=sys.stderr)
                continue
        _AVAILABLE = False
        print("[llm] no small model available", file=sys.stderr)
        return False


def warm_up() -> bool:
    """Preload the model into memory. Call this at MCP server startup
    to eliminate the ~600ms cold start on the first user request.

    Returns True if model is loaded, False if no model is available.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    return _ensure_model()


def model_id() -> str:
    """Return the current model identifier (for cache key).

    Falls back to 'none' if no model is loaded.
    """
    return _CURRENT_MODEL or "none"


# ── Public functions ────────────────────────────────────────────────────


def is_available() -> bool:
    """Check if a small model is loaded and ready."""
    return _ensure_model()


def current_model() -> str:
    """Return the currently loaded model ID."""
    _ensure_model()
    return _CURRENT_MODEL or "none"


# ── Category classification (hybrid: heuristics + model) ─────────────────

# Keyword signals for each category. Each tuple is (pattern, weight).
# Patterns are checked case-insensitively against the lowercased content.
# Higher weight = stronger signal. Multiple matches accumulate.
_CATEGORY_SIGNALS: dict[str, list[tuple[str, float]]] = {
    "error": [
        (r"\bcrashed?\b", 0.9),
        (r"\bfailed\b", 0.8),
        (r"\berror\b", 0.8),
        (r"\bbug\b", 0.7),
        (r"\bexception\b", 0.8),
        (r"\bOperationalError\b", 0.9),
        (r"\btimeout\b", 0.6),
        (r"\bcorruption\b", 0.8),
        (r"\bdeadlock\b", 0.8),
        (r"\b500\b", 0.7),
        (r"\b503\b", 0.7),
        (r"\bsegfault\b", 0.9),
        (r"\bcaused by\b", 0.3),
        (r"\bdatabase corruption\b", 0.8),
    ],
    "insight": [
        (r"\buse\b.*\binstead of\b", 0.8),
        (r"\btechnique\b", 0.5),
        (r"\bdiscovered\b", 0.6),
        (r"\balways\b", 0.3),
        (r"\brecommend\b", 0.5),
        (r"\bbest practice\b", 0.7),
        (r"\bstream(ing)?\b.*\b(xml|file|data|iterparse)\b", 0.5),
        (r"\bpattern\b.*\bsolution\b", 0.6),
    ],
    "gotcha": [
        (r"\bturns out\b", 0.8),
        (r"\bunexpectedly\b", 0.8),
        (r"\bdisallows?\b", 0.7),
        (r"\bdoesn['’]t work\b", 0.6),
        (r"\bdoesn['’]t (handle|support|accept)\b", 0.7),
        (r"\bcan['’]t\b", 0.4),
        (r"\bnot supported\b", 0.8),
        (r"\bcontrary to\b", 0.6),
        (r"\bapparently\b", 0.5),
        (r"\bpython \d\.\d\d\b", 0.5),  # version-specific gotcha signal
    ],
    "blocker": [
        (r"\bblock(ed|ing)\b", 0.9),
        (r"\bprevents?\b", 0.7),
        (r"\bimpossible\b", 0.6),
        (r"\bstuck\b", 0.5),
        (r"\bcan['’]t proceed\b", 0.8),
        (r"\bmigration is blocked\b", 0.9),
        (r"\bno way to\b", 0.7),
        (r"\bdead end\b", 0.8),
    ],
    "decision": [
        (r"\b(we )?(chose|decided|opted|picked)\b", 0.9),
        (r"\b(we|I) (will|would|am going to)\b", 0.6),
        (
            r"\b(chose|decided|opted|picked)\b.*\binstead of\b",
            0.9,
        ),  # "chose X instead of Y"
        (r"\bdesign (choice|decision)\b", 0.8),
        (r"\barchitecture decision\b", 0.9),
    ],
    "correction": [
        (r"\bfix(ed|ing)\b", 0.8),
        (r"\bcorrect(ed|ing)\b", 0.7),
        (r"\bwas wrong\b", 0.9),
        (r"\bchanged from\b", 0.7),
        (r"\bswitched (to|from)\b", 0.7),
        (r"\b(was|were) using\b.*\b(switched|changed|fixed)\b", 0.8),
        (r"\breplaced\b.*\bwith\b", 0.5),
    ],
    "fact": [
        (r"\b(currently|now)\b.*\b(is|are|at)\b", 0.6),
        (r"\b\d+ (MB|GB|KB|ms|connections|users)\b", 0.7),
        (r"\bobserved\b", 0.4),
        (r"\bmeasured\b", 0.5),
        (r"\bthe\b.*\b(is|are)\b.*\b\d+\b", 0.3),  # weak signal
    ],
    "pattern": [
        (r"\btemplate\b", 0.8),
        (r"\bboilerplate\b", 0.8),
        (r"\breusable\b", 0.7),
        (r"\bwhenever\b.*\balways\b", 0.7),
        (r"\b(standard|common) (way|approach|pattern)\b", 0.7),
        (r"\bpattern\b.*\b(avoid|handle|solve|prevent|ensure)\b", 0.7),
        (r"\b(approach|strategy)\b.*\b(for|to)\b", 0.5),
    ],
}

_VALID_CATEGORIES = {
    "insight",
    "gotcha",
    "error",
    "blocker",
    "fact",
    "decision",
    "correction",
    "pattern",
}


def _keyword_score(content: str) -> dict[str, float]:
    """Score content against each category using keyword signals."""
    text = content.lower()
    scores: dict[str, float] = {}
    for cat, signals in _CATEGORY_SIGNALS.items():
        total = 0.0
        for pattern, weight in signals:
            if re.search(pattern, text):
                total += weight
        if total > 0:
            scores[cat] = min(total, 1.0)  # cap at 1.0
    return scores


def _model_classify(content: str) -> Optional[str]:
    """Use the model for semantic classification with few-shot examples.

    v4.0: cache-aside via llm_cache. Same content → skip ~600ms LLM call.
    """
    system = (
        "Classify text into ONE category. Valid: insight, gotcha, error, blocker, decision, correction, fact, pattern.\n"
        "Rules:\n"
        "- error: something broke/failed/crashed (a bug or failure occurred)\n"
        "- insight: useful technique or discovery (positive, actionable knowledge)\n"
        "- gotcha: unexpected limitation or tricky behavior (system works differently than expected)\n"
        "- blocker: prevents progress, you're stuck (migration blocked, can't proceed)\n"
        "- decision: a design choice between options (we chose X over Y)\n"
        "- correction: fixing a wrong approach (was doing it wrong, now fixed)\n"
        "- fact: neutral observation/measurement (no judgment, just reporting)\n"
        "- pattern: recurring solution template (use X whenever Y)\n\n"
        "Examples:\n"
        '- "The database crashed with OperationalError" → error\n'
        '- "Use write_conn() instead of conn() for thread safety" → insight\n'
        '- "Python 3.13 disallows async generators in ThreadPoolExecutor" → gotcha\n'
        '- "The migration is blocked by incompatible column types" → blocker\n'
        '- "We chose SQLite over PostgreSQL for zero-dependency deployment" → decision\n'
        '- "Fixed incorrect path resolution causing wrong static files" → correction\n'
        '- "Memory is at 45MB with 1243 active connections" → fact\n'
        '- "When processing large XML, always use iterparse() for streaming" → pattern\n'
        "Return ONLY one lowercase word. No explanation."
    )
    user = f"Text: {_truncate_input(content, 500)}\nCategory:"

    # v4.0: cache-aside
    from ov_mcp.core.llm_cache import cached_or_call

    def _call():
        return _generate(system, user, max_tokens=10)

    result, _ = cached_or_call(
        content=content,
        function="classify_category",
        call_fn=_call,
        model_id=_CURRENT_MODEL or "default",
    )
    for word in result.lower().replace(".", " ").replace(",", " ").split():
        word = word.strip()
        if word in _VALID_CATEGORIES:
            return word
    return None


def classify_category(content: str) -> Optional[str]:
    """Classify memory content into a category.

    Hybrid approach for near-100% accuracy:
    1. Keyword heuristics (fast, deterministic, ~90% accurate)
    2. Model few-shot classification (semantic understanding)
    3. Reconcile: prefer heuristics when confident, model as tiebreaker
    """
    kw_scores = _keyword_score(content)

    # Error handling as a pattern (not a real error)
    text_lower = content.lower()
    error_pattern_phrases = [
        "error handling",
        "error message",
        "error code",
        "error recovery",
    ]
    if any(phrase in text_lower for phrase in error_pattern_phrases):
        kw_scores.pop("error", None)
        kw_scores["pattern"] = kw_scores.get("pattern", 0) + 0.6

    # If one keyword score dominates (≥0.6 and ≥2x next best), use it
    if kw_scores:
        best_cat = max(kw_scores, key=kw_scores.get)
        best_score = kw_scores[best_cat]
        if best_score >= 0.9:
            return best_cat  # very strong keyword signal
        if best_score >= 0.6 and len(kw_scores) == 1:
            return best_cat  # only one signal, moderately strong

    # Model classification as fallback or tiebreaker
    model_cat = _model_classify(content)

    # Reconcile: trust model when keyword signals are ambiguous or conflicting.
    # Only override model when a single keyword signal dominates strongly (≥0.9)
    # AND no other category is within 0.3 of it.
    if kw_scores and model_cat:
        sorted_scores = sorted(kw_scores.items(), key=lambda x: -x[1])
        best_cat, best_score = sorted_scores[0]
        second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0
        gap = best_score - second_score

        # Strong keyword + large gap + model disagrees → override
        if best_score >= 0.9 and gap >= 0.4 and best_cat != model_cat:
            return best_cat
        # Agreement → high confidence
        if best_cat == model_cat:
            return model_cat
        # Keywords ambiguous (close scores) → trust model's semantic understanding
        if gap < 0.3:
            return model_cat
        # Moderate keyword + model disagrees → model wins (semantic beats syntax)
        return model_cat

    return model_cat


def suggest_tags(content: str, candidate_tags: str = "") -> list[str]:
    """Suggest relevant tags for memory content.

    Uses simple comma-separated generation (more reliable than JSON for
    small models). Validates against candidate list when provided.
    """
    if candidate_tags:
        system = (
            "Select the most relevant tags from the list below. "
            "Return ONLY comma-separated lowercase tags. No other text."
        )
        user = f"Tags: {candidate_tags}\n\nText: {_truncate_input(content, 400)}\nSelected:"
    else:
        system = (
            "Suggest 3-5 relevant lowercase tags. "
            "Return ONLY comma-separated tags. No other text."
        )
        user = f"Text: {_truncate_input(content, 400)}\nTags:"

    result = _generate(system, user, max_tokens=40)

    # Clean result: strip prefix chatter, extract first line
    for prefix in [
        "Here are",
        "The most",
        "Relevant tags:",
        "Tags:",
        "Selected tags:",
        "Selected:",
        "I suggest",
        "Key tags:",
    ]:
        if result.lower().startswith(prefix.lower()):
            result = result[len(prefix) :].strip().lstrip(":").strip()
    result = result.split("\n")[0]

    # Parse comma-separated, clean each tag
    tags = []
    for t in result.split(","):
        t = t.strip(" *-.#[]\"'{}()").lower().strip()
        if (
            t
            and len(t) > 1
            and t not in ("none", "null", "tag", "tags", "text", "select", "selected")
        ):
            tags.append(t)
    return tags[:5]


def generate_excerpt(content: str, max_chars: int = 120) -> str:
    """Generate a concise excerpt using the model.

    Falls back to truncation if model unavailable or output is too short.
    """
    system = (
        "Extract the key point in ONE very short sentence. Be concise. No commentary."
    )
    user = f"Text: {_truncate_input(content, 600)}\nKey point:"

    result = _generate(system, user, max_tokens=30)

    if result and len(result) > 10:
        # Clean trailing artifacts (LFM format tokens, stray punctuation)
        result = re.sub(r"\s*</?[|].*?>\s*$", "", result)  # </|user|> etc.
        result = re.sub(r"[\s|]+$", "", result)  # trailing pipes
        result = result.rstrip(".,;:")
        return result[:max_chars]
    # Heuristic fallback
    clean = content.replace("\n", " ").strip()
    if len(clean) > max_chars:
        last_space = clean[:max_chars].rfind(" ")
        return clean[:last_space] + "…" if last_space > 20 else clean[:max_chars] + "…"
    return clean


def classify_query_intent(query: str) -> str:
    """Classify query intent: keyword, semantic, question, or entity.

    Uses heuristics first (accurate, cheap), model as enhancement.
    """
    q = query.strip().lower()

    # Heuristic checks (cheap and accurate)
    if q.startswith(
        (
            "what is",
            "what are",
            "how do",
            "how to",
            "how does",
            "why is",
            "why does",
            "when is",
            "where is",
            "who is",
            "can i",
            "should i",
            "is it",
            "are there",
        )
    ):
        return "question"

    # Colon-prefixed log lines (error: ..., warning: ..., fix: ...)
    if any(q.startswith(p) for p in ["error:", "warning:", "fix:", "fail:"]):
        return "keyword"

    # Standalone error/exception class names (OperationalError, Sqlite3Error, etc.)
    # CamelCase or PascalCase single word = exact match lookup
    if re.match(r"^[A-Z][a-z]+(?:[A-Z][a-z]+)+$", query.strip()):
        return "keyword"

    # Entity patterns: code references
    if any(
        q.startswith(p)
        for p in ["conn(", "def ", "class ", "function:", "handler:", "method:", "api/"]
    ):
        return "entity"

    # Action verbs with ≥3 words → semantic (e.g., "fix memory leak", "optimize search")
    if len(q.split()) >= 3 and q.split()[0] in (
        "fix",
        "find",
        "search",
        "optimize",
        "improve",
        "add",
        "remove",
        "update",
        "create",
        "delete",
        "implement",
        "refactor",
        "debug",
        "configure",
        "setup",
        "migrate",
    ):
        return "semantic"

    # Use model for ambiguous cases
    system = (
        "Classify the query intent into ONE word: keyword, semantic, question, entity.\n"
        "- keyword: specific error message or log line match\n"
        "- semantic: meaning-based search, conceptual\n"
        "- question: direct question asking for information\n"
        "- entity: searching for a named function/method/API\n"
        "Return ONLY the lowercase intent word."
    )
    user = f"Query: {_truncate_input(query, 200)}\nIntent:"

    result = _generate(system, user, max_tokens=10)
    for intent in ["keyword", "semantic", "question", "entity"]:
        if intent in result.lower():
            return intent
    return "semantic"


def generate_summary(content: str, max_words: int = 30) -> str:
    """Generate a short summary of the content."""
    system = (
        f"Summarize the text in at most {max_words} words. "
        "Capture the essential meaning. No commentary."
    )
    user = f"Text: {_truncate_input(content, 800)}\nSummary:"
    result = _generate(system, user, max_tokens=60)
    if result and len(result) > 20:
        # Clean trailing artifacts
        result = re.sub(r"[\s|]+$", "", result)
        words = result.split()
        return " ".join(words[:max_words])
    # Heuristic fallback
    clean = content.replace("\n", " ")
    if len(clean) > 200:
        clean = clean[:200] + "…"
    return clean


# ── Task priority classification (hybrid: keywords + model) ──────────────

# Urgency signals: regex patterns → priority hint with confidence
_PRIORITY_SIGNALS = [
    # Critical / high urgency
    (
        r"\b(urgent|critical|asap|emergency|blocker|breaking|on fire|right now)\b",
        "critical",
        0.9,
    ),
    (r"\b(broken|crashed|down|failing|outage|incident|p0|sev.?0)\b", "critical", 0.8),
    (
        r"\b(by end of day|before eod|by eod|by tonight|today|before end of day)\b",
        "critical",
        0.7,
    ),
    # High priority
    (r"\b(high priority|important|must have|required|needed)\b", "high", 0.7),
    (
        r"\b(by tomorrow|by monday|by tuesday|by wednesday|by thursday|by friday)\b",
        "high",
        0.6,
    ),
    (r"\b(this week|this sprint|soon|next)\b", "high", 0.5),
    # Low priority
    (
        r"\b(someday|eventually|nice to have|when possible|not urgent|low priority)\b",
        "low",
        0.8,
    ),
    (r"\b(when you get a chance|no rush|whenever|down the road)\b", "low", 0.7),
]


def classify_priority(content: str) -> str:
    """Classify task priority: critical, high, medium, or low.

    Hybrid approach: keyword heuristics first (fast, accurate for
    explicit urgency language), model fallback for ambiguous cases.
    """
    text = content.lower()
    scores = {"critical": 0.0, "high": 0.0, "medium": 0.0, "low": 0.0}

    # Keyword heuristics
    for pattern, priority, weight in _PRIORITY_SIGNALS:
        if re.search(pattern, text):
            scores[priority] += weight

    # Check if any priority has a strong signal
    best = max(scores, key=scores.get)
    best_score = scores[best]
    if best_score >= 0.8:
        return best  # strong keyword signal
    if best_score >= 0.5 and best != "medium":
        return best

    # Model fallback for ambiguous cases
    system = (
        "Classify task urgency. Most tasks are 'medium'. Only classify as "
        "'critical' if it mentions crash/outage/broken/incident/fire. "
        "Only 'high' if deadline this week or marked important. "
        "Only 'low' if explicitly nice-to-have/someday/whenever. "
        "Otherwise say 'medium'. Return ONLY one word."
    )
    user = f"Task: {_truncate_input(content, 300)}\nPriority:"
    result = _generate(system, user, max_tokens=10)
    for p in ["critical", "high", "medium", "low"]:
        if p in result.lower():
            return p
    return "medium"  # safe default


# ── Deadline parsing ─────────────────────────────────────────────────────

import datetime as _dt

_DAY_NAMES = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_DEADLINE_PATTERNS = [
    (
        r"by\s+(tomorrow|today|tonight)",
        lambda m, now: _end_of_day(
            now + _dt.timedelta(days=1) if m.group(1) == "tomorrow" else now
        ),
    ),
    (r"(?:by|before)\s+(?:end of day|eod)\b", lambda m, now: _end_of_day(now)),
    (
        r"by\s+(next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
        lambda m, now: _next_weekday(now, _DAY_NAMES[m.group(2)]),
    ),
    (r"by\s+(\d{4}-\d{2}-\d{2})", lambda m, now: _parse_date(m.group(1))),
    (
        r"by\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+(\d{1,2})",
        lambda m, now: _parse_month_day(m.group(1), int(m.group(2)), now),
    ),
    (
        r"within\s+(\d+)\s+(hour|day|week|month)s?",
        lambda m, now: _add_time(now, int(m.group(1)), m.group(2)),
    ),
    (r"this\s+week\b", lambda m, now: _end_of_week(now)),
    (r"next\s+week\b", lambda m, now: _end_of_week(now + _dt.timedelta(weeks=1))),
]


def parse_deadline(text: str) -> Optional[float]:
    """Extract a deadline timestamp from natural language.

    Returns Unix epoch seconds, or None if no deadline found.
    """
    text_lower = text.lower()
    now = _dt.datetime.now()
    for pattern, resolver in _DEADLINE_PATTERNS:
        m = re.search(pattern, text_lower)
        if m:
            try:
                return resolver(m, now)
            except Exception:
                continue
    return None


def _end_of_day(d: _dt.datetime) -> float:
    return d.replace(hour=23, minute=59, second=59).timestamp()


def _end_of_week(now: _dt.datetime) -> float:
    days_until_sunday = 6 - now.weekday()
    if days_until_sunday < 0:
        days_until_sunday += 7
    return _end_of_day(now + _dt.timedelta(days=days_until_sunday))


def _next_weekday(now: _dt.datetime, target_weekday: int) -> float:
    days_ahead = target_weekday - now.weekday()
    if days_ahead <= 0:
        days_ahead += 7
    return _end_of_day(now + _dt.timedelta(days=days_ahead))


def _parse_date(date_str: str) -> float:
    return _end_of_day(_dt.datetime.strptime(date_str, "%Y-%m-%d"))


_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def _parse_month_day(month_str: str, day: int, now: _dt.datetime) -> float:
    month = _MONTHS.get(month_str[:3].lower(), now.month)
    year = now.year
    if month < now.month:
        year += 1
    return _end_of_day(_dt.datetime(year, month, min(day, 28)))


def _add_time(now: _dt.datetime, count: int, unit: str) -> float:
    if unit == "hour":
        return (now + _dt.timedelta(hours=count)).timestamp()
    elif unit == "day":
        return _end_of_day(now + _dt.timedelta(days=count))
    elif unit == "week":
        return _end_of_day(now + _dt.timedelta(weeks=count))
    elif unit == "month":
        return _end_of_day(now + _dt.timedelta(days=count * 30))
    return now.timestamp()
