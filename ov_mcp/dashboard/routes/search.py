"""GET /api/search?q=... — cross-system search like memory_recall.

Searches across memories (FTS5 + LIKE), skills, bookmarks, snippets,
and decisions. Returns ranked results with system, uri, category, and
snippet — the same shape an agent would see from memory_recall.
"""

from ov_mcp.dashboard.db import conn, safe_json


def _fts5_query(q: str) -> str:
    """Build a safe FTS5 MATCH query from user input.

    Escapes special chars and wraps each token in double-quotes
    for exact-ish matching.
    """
    import re

    safe = re.sub(r"[^\w\s-]", "", q)
    tokens = [t for t in safe.split() if t]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens)


def handle(req, params):
    q = req["query"].get("q", "")
    limit = int(req["query"].get("limit", 20))

    if not q or not q.strip():
        return {"results": [], "query": q}

    results = []
    c = conn()

    # ── Memories: FTS5 MATCH (primary) + LIKE fallback ──
    try:
        safe_q = _fts5_query(q)
        rows = c.execute(
            "SELECT m.uri, m.category, COALESCE(m.excerpt, m.content, '') as text "
            "FROM memories_fts fts "
            "JOIN memories m ON m.id = fts.rowid "
            "LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
            "WHERE memories_fts MATCH ? AND COALESCE(mc.archived, 0) = 0 "
            "ORDER BY rank LIMIT ?",
            (safe_q, limit),
        ).fetchall()
        for r in rows:
            results.append(
                {
                    "system": "memory",
                    "uri": r["uri"],
                    "category": r["category"],
                    "text": (r["text"] or "")[:150],
                    "source": "fts5",
                }
            )
    except Exception:
        pass

    # LIKE fallback for memories if FTS5 returned few results
    if len(results) < 3:
        try:
            like_q = f"%{q}%"
            existing = {r["uri"] for r in results}
            rows = c.execute(
                "SELECT m.uri, m.category, COALESCE(m.excerpt, m.content, '') as text "
                "FROM memories m "
                "LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
                "WHERE (m.content LIKE ? OR m.excerpt LIKE ?) "
                "AND COALESCE(mc.archived, 0) = 0 "
                "ORDER BY m.created_at DESC LIMIT ?",
                (like_q, like_q, limit),
            ).fetchall()
            for r in rows:
                if r["uri"] not in existing:
                    results.append(
                        {
                            "system": "memory",
                            "uri": r["uri"],
                            "category": r["category"],
                            "text": (r["text"] or "")[:150],
                            "source": "like",
                        }
                    )
        except Exception:
            pass

    # ── Skills (triggers + content) ──
    try:
        like_q = f"%{q}%"
        rows = c.execute(
            "SELECT name, triggers, content FROM skills "
            "WHERE COALESCE(archived,0)=0 AND (name LIKE ? OR content LIKE ? OR triggers LIKE ?) "
            "ORDER BY last_used_at DESC LIMIT ?",
            (like_q, like_q, like_q, limit // 2),
        ).fetchall()
        for r in rows:
            triggers = safe_json(r["triggers"])
            results.append(
                {
                    "system": "skill",
                    "name": r["name"],
                    "triggers": triggers[:5],
                    "text": (r["content"] or "")[:120],
                    "source": "like",
                }
            )
    except Exception:
        pass

    # ── Bookmarks (title + description + tags) ──
    try:
        like_q = f"%{q}%"
        rows = c.execute(
            "SELECT uri, title, url, description, tags FROM bookmarks "
            "WHERE COALESCE(archived,0)=0 AND (title LIKE ? OR description LIKE ? OR tags LIKE ?) "
            "ORDER BY created_at DESC LIMIT ?",
            (like_q, like_q, like_q, limit // 2),
        ).fetchall()
        for r in rows:
            results.append(
                {
                    "system": "bookmark",
                    "uri": r["uri"],
                    "title": r["title"],
                    "url": r["url"],
                    "text": (r["description"] or r["title"] or "")[:120],
                    "source": "like",
                }
            )
    except Exception:
        pass

    # ── Snippets (title + code + description) ──
    try:
        like_q = f"%{q}%"
        rows = c.execute(
            "SELECT uri, title, language, description, code FROM snippets "
            "WHERE COALESCE(archived,0)=0 AND (title LIKE ? OR description LIKE ? OR code LIKE ?) "
            "ORDER BY created_at DESC LIMIT ?",
            (like_q, like_q, like_q, limit // 2),
        ).fetchall()
        for r in rows:
            results.append(
                {
                    "system": "snippet",
                    "uri": r["uri"],
                    "title": r["title"],
                    "language": r["language"],
                    "text": (r["description"] or (r["code"] or "")[:120]),
                    "source": "like",
                }
            )
    except Exception:
        pass

    # ── Decisions (title + choice + context) ──
    try:
        like_q = f"%{q}%"
        rows = c.execute(
            "SELECT uri, title, choice, context, status FROM decisions "
            "WHERE COALESCE(archived,0)=0 AND (title LIKE ? OR choice LIKE ? OR context LIKE ?) "
            "ORDER BY created_at DESC LIMIT ?",
            (like_q, like_q, like_q, limit // 2),
        ).fetchall()
        for r in rows:
            results.append(
                {
                    "system": "decision",
                    "uri": r["uri"],
                    "title": r["title"],
                    "status": r["status"],
                    "text": (r["choice"] or r["title"] or "")[:120],
                    "source": "like",
                }
            )
    except Exception:
        pass

    c.close()
    return {"results": results[:limit], "query": q, "total": len(results)}


def register(router):
    router.get("/api/search", handle)
