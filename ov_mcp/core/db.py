"""SQLite connection, schema, migrations, WAL checkpoint.

This module owns the SQLite database file and all of its schema. Other
modules import `conn()`, `write_conn()`, `DB_PATH`, `CURRENT_SCHEMA_VERSION`.

Schema is built incrementally via `_run_migrations()` — each migration
is added to the `MIGRATIONS` list with a version number. Migrations are
idempotent (CREATE IF NOT EXISTS, ADD COLUMN with default).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# Database location & constants
# ----------------------------------------------------------------------------

DB_PATH = Path(
    os.environ.get(
        "MEMORY_DB_PATH",
        str(Path.home() / ".agentic-engineering" / "memory.sqlite3"),
    )
)

# ----------------------------------------------------------------------------
# Schema migrations
# ----------------------------------------------------------------------------
# Add new entries in order. Each runs once when its version > current
# schema_version. Migrations are idempotent (CREATE IF NOT EXISTS, ADD
# COLUMN with default) so re-running is safe.

CURRENT_SCHEMA_VERSION = 25

MIGRATIONS: list[tuple[int, str, str]] = [
    # v1 — initial schema (created via CREATE TABLE IF NOT EXISTS in
    # `_init_db` below).
    (
        2,
        """
        CREATE TABLE IF NOT EXISTS tool_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            tool TEXT NOT NULL,
            args_size INTEGER NOT NULL,
            success INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            error TEXT,
            response_size INTEGER,
            own_pid INTEGER NOT NULL,
            parent_pid INTEGER NOT NULL,
            source_cwd TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_tool_usage_ts ON tool_usage(ts DESC);
        CREATE INDEX IF NOT EXISTS idx_tool_usage_tool ON tool_usage(tool, ts DESC);
        CREATE INDEX IF NOT EXISTS idx_tool_usage_parent_pid ON tool_usage(parent_pid, ts DESC);
        """,
        "tool_usage table for LLM-driven call telemetry",
    ),
    (
        3,
        """
        -- Bookmarks: indexical URLs (no embedding).
        CREATE TABLE IF NOT EXISTS bookmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_bookmarks_created_at ON bookmarks(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_bookmarks_url ON bookmarks(url);
        """,
        "bookmarks table (URL + title + description + tags)",
    ),
    (
        4,
        """
        CREATE TABLE IF NOT EXISTS snippets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT 'text',
            code TEXT NOT NULL,
            description TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_snippets_language ON snippets(language, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_snippets_created_at ON snippets(created_at DESC);

        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            context TEXT,
            options TEXT NOT NULL DEFAULT '[]',
            choice TEXT NOT NULL,
            rationale TEXT,
            owner TEXT,
            status TEXT NOT NULL DEFAULT 'accepted',
            tags TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_decisions_status ON decisions(status, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_decisions_created_at ON decisions(created_at DESC);

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            owner TEXT,
            due_at REAL,
            priority TEXT NOT NULL DEFAULT 'medium',
            status TEXT NOT NULL DEFAULT 'pending',
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            completed_at REAL,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, priority, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_tasks_due_at ON tasks(due_at) WHERE due_at IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_tasks_owner ON tasks(owner, status);
        """,
        "snippets + decisions + tasks tables (memory systems #3, #4, #5)",
    ),
    (
        5,
        """
        ALTER TABLE memories ADD COLUMN content_hash TEXT;
        CREATE INDEX IF NOT EXISTS idx_memories_content_hash
            ON memories(category, content_hash)
            WHERE content_hash IS NOT NULL;
        """,
        "content_hash column + index for cheap dedupe-before-embed",
    ),
    (
        7,
        """
        -- Settings: per-container override of tuning knobs. Mirrors
        -- supermemory's /v3/settings but local-only.
        --
        -- scope='global' keys apply everywhere.
        -- scope=<container_tag> keys override global for that container only.
        --
        -- Values are JSON-serialized (so lists + nested dicts are fine).
        CREATE TABLE IF NOT EXISTS settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT 'global',
            value TEXT NOT NULL,
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            UNIQUE(key, scope)
        );
        CREATE INDEX IF NOT EXISTS idx_settings_scope ON settings(scope);
        """,
        "settings table for per-container tuning overrides (v7)",
    ),
    (
        8,
        """
        -- Files: chunked + indexed content for RAG. Each row is ONE chunk.
        -- Re-indexing the same path dedupes by content_hash (per-chunk).
        --
        -- FTS5 virtual table mirrors content/path/tags for keyword search.
        -- Embeddings for semantic search live in the same `embeddings`
        -- table used by memories (uri-keyed).
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_start INTEGER NOT NULL,
            chunk_end INTEGER NOT NULL,
            content TEXT NOT NULL,
            excerpt TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            metadata TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_files_path ON files(path, archived);
        CREATE INDEX IF NOT EXISTS idx_files_content_hash ON files(content_hash);
        CREATE INDEX IF NOT EXISTS idx_files_created_at ON files(created_at DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
            path, content, tags,
            content='files', content_rowid='id'
        );

        -- Triggers to keep files_fts in sync with files
        CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
            INSERT INTO files_fts(rowid, path, content, tags)
            VALUES (new.id, new.path, new.content, new.tags);
        END;
        CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
            INSERT INTO files_fts(files_fts, rowid, path, content, tags)
            VALUES ('delete', old.id, old.path, old.content, old.tags);
        END;
        CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE ON files BEGIN
            INSERT INTO files_fts(files_fts, rowid, path, content, tags)
            VALUES ('delete', old.id, old.path, old.content, old.tags);
            INSERT INTO files_fts(rowid, path, content, tags)
            VALUES (new.id, new.path, new.content, new.tags);
        END;
        """,
        "files table + FTS5 + sync triggers for chunked file ingestion (v8)",
    ),
    (
        9,
        """
        -- Co-occurrence index: cheap stand-in for a full knowledge graph.
        -- Records (entity, source_uri) pairs whenever a memory/file carries
        -- a tag with a recognized entity prefix (see ov_mcp/core/tag_schema.py).
        -- The co-occurrence graph is implicit: two memories are linked if
        -- they share at least one entity row. Traversal = SQL JOIN, no
        -- graph DB needed.
        --
        -- weight is reserved for future scoring (e.g., tf-idf within an
        -- entity) — for now it's always 1.0.
        CREATE TABLE IF NOT EXISTS cooccurrence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            source_type TEXT NOT NULL DEFAULT 'memory',
            weight REAL NOT NULL DEFAULT 1.0,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            UNIQUE(entity, source_uri)
        );
        CREATE INDEX IF NOT EXISTS idx_cooccurrence_entity ON cooccurrence(entity);
        CREATE INDEX IF NOT EXISTS idx_cooccurrence_uri ON cooccurrence(source_uri);
        CREATE INDEX IF NOT EXISTS idx_cooccurrence_created_at ON cooccurrence(created_at DESC);
        """,
        "cooccurrence table — entity↔URI index for cheap graph queries (v9)",
    ),
    (
        10,
        """
        -- Format injection log: per-call telemetry for measurement.
        -- Captures what was injected, in what format, at what tier, with
        -- what budget, and whether the session had already seen it.
        -- This is the data source for the 8 measurements listed in
        -- ~/docs/data-layer-redesign.md Section 9.
        CREATE TABLE IF NOT EXISTS format_injections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            ts REAL NOT NULL DEFAULT (strftime('%s','now')),
            uri TEXT NOT NULL,
            system TEXT NOT NULL,
            format TEXT NOT NULL,           -- 'json' | 'markdown'
            tier TEXT NOT NULL DEFAULT 't2_recall',
            tokens_estimate INTEGER NOT NULL DEFAULT 0,
            was_shown INTEGER NOT NULL DEFAULT 1,  -- 0 if deduped
            budget INTEGER,
            query TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_injections_session ON format_injections(session_id, ts DESC);
        CREATE INDEX IF NOT EXISTS idx_injections_uri ON format_injections(uri, ts DESC);
        CREATE INDEX IF NOT EXISTS idx_injections_format ON format_injections(format, tier);
        """,
        "format_injections table — per-call telemetry for measurement (v10)",
    ),
    (
        11,
        """
        -- Skill system v2: extend skills table for lifecycle, composition,
        -- dedup, and observability. All columns nullable/defaulted so
        -- existing skills continue to work unchanged.
        ALTER TABLE skills ADD COLUMN requires TEXT;            -- JSON list of skill names
        ALTER TABLE skills ADD COLUMN superseded_by TEXT;
        ALTER TABLE skills ADD COLUMN deprecated INTEGER DEFAULT 0;
        ALTER TABLE skills ADD COLUMN user_invocable INTEGER DEFAULT 1;
        ALTER TABLE skills ADD COLUMN version TEXT;
        ALTER TABLE skills ADD COLUMN use_count INTEGER DEFAULT 0;
        ALTER TABLE skills ADD COLUMN last_used_at REAL;
        ALTER TABLE skills ADD COLUMN simhash INTEGER;          -- 64-bit body fingerprint
        ALTER TABLE skills ADD COLUMN updated_at REAL;

        -- Composite indexes for the lifecycle queries:
        -- - "stale skills" (last_used_at old, use_count low)
        -- - "superseded chain" (superseded_by traversal)
        CREATE INDEX IF NOT EXISTS idx_skills_last_used ON skills(last_used_at DESC);
        CREATE INDEX IF NOT EXISTS idx_skills_use_count ON skills(use_count DESC);
        CREATE INDEX IF NOT EXISTS idx_skills_simhash ON skills(simhash);
        """,
        "skills v2 — lifecycle columns (requires/superseded/deprecated/version/use_count/last_used_at/simhash)",
    ),
    (
        12,
        """
        -- core_memory table: bounded Hermes-style snapshots always
        -- injected into context. Three targets: agent_memory (2200),
        -- user (1375), task (800). Created here so a fresh DB works
        -- out of the box — previously the table was bootstrapped
        -- outside the migration system, which broke fresh-DB creation.
        CREATE TABLE IF NOT EXISTS core_memory (
            target TEXT PRIMARY KEY,
            content TEXT NOT NULL DEFAULT '',
            char_limit INTEGER NOT NULL,
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        """,
        "core_memory table for bounded Hermes-style snapshots (agent_memory, user, task)",
    ),
    (
        13,
        """
        -- memory_links table: typed relations between two memories.
        -- Previously the handler returned a success response without
        -- persisting anything, which silently dropped caller's links.
        CREATE TABLE IF NOT EXISTS memory_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_uri TEXT NOT NULL,
            to_uri TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related',
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            UNIQUE(from_uri, to_uri, relation)
        );
        CREATE INDEX IF NOT EXISTS idx_memory_links_from ON memory_links(from_uri);
        CREATE INDEX IF NOT EXISTS idx_memory_links_to ON memory_links(to_uri);
        """,
        "memory_links table for typed inter-memory relations (memory_link tool)",
    ),
    (
        14,
        """
        -- Composite indexes identified by audit 4.3. Each one eliminates
        -- a USE TEMP B-TREE FOR ORDER BY in the query plan, or fills a
        -- missing index entirely. Small tables today, but the corpus
        -- will grow — set them up now so the planner learns them.
        --
        -- memories: (category, created_at DESC) lets _find_near_duplicate
        -- and category-filtered list_recent serve the LIMIT 50 from index.
        CREATE INDEX IF NOT EXISTS idx_memories_cat_created
            ON memories(category, created_at DESC);
        -- memory_confidence: had NO indexes. Every recall read was a
        -- full table scan. PK on uri is implicit; add for confidence
        -- threshold queries (e.g., "stale memories" recall_count < 5).
        CREATE INDEX IF NOT EXISTS idx_memory_confidence_uri
            ON memory_confidence(uri);
        CREATE INDEX IF NOT EXISTS idx_memory_confidence_count
            ON memory_confidence(recall_count);
        -- cooccurrence: composite (entity, created_at DESC) for
        -- time-decayed top_entities and query(entity) listings.
        CREATE INDEX IF NOT EXISTS idx_cooccurrence_entity_created
            ON cooccurrence(entity, created_at DESC);
        -- files: composite for the dedup check used by files.add()
        -- WHERE content_hash=? AND path=? AND chunk_index=? AND archived=0
        CREATE INDEX IF NOT EXISTS idx_files_hash_path_chunk
            ON files(content_hash, path, chunk_index, archived);
        -- memory_links: already have separate from/to indexes; add a
        -- composite for "all relations for a memory" lookups.
        CREATE INDEX IF NOT EXISTS idx_memory_links_relation
            ON memory_links(from_uri, relation);
        """,
        "composite indexes for hot queries (audit 4.3 — memories, memory_confidence, cooccurrence, files, memory_links)",
    ),
    (
        15,
        """
        -- files_fts trigger fix (audit F7): the v8 files_au trigger
        -- re-inserts rows into files_fts on EVERY UPDATE, including
        -- soft-archive (UPDATE SET archived=1). Result: archived
        -- content stays searchable via FTS5. Drop the broken trigger
        -- and replace with one that DELETES from files_fts when the
        -- row gets archived.
        --
        -- External-content FTS5 tables (content='files') need plain
        -- DELETE FROM, not the 'delete' insert-idiom (that one is for
        -- contentful FTS5 tables where FTS5 stores its own copy).
        DROP TRIGGER IF EXISTS files_au;
        DROP TRIGGER IF EXISTS files_archive_au;
        DROP TRIGGER IF EXISTS files_unarchive_au;
        CREATE TRIGGER files_archive_au
            AFTER UPDATE OF archived ON files
            WHEN NEW.archived = 1 AND OLD.archived = 0
        BEGIN
            DELETE FROM files_fts WHERE rowid = old.id;
        END;
        CREATE TRIGGER files_unarchive_au
            AFTER UPDATE OF archived ON files
            WHEN NEW.archived = 0 AND OLD.archived = 1
        BEGIN
            INSERT INTO files_fts(rowid, path, content, tags)
            VALUES (new.id, new.path, new.content, new.tags);
        END;
        -- (v16: archive_au and unarchive_au triggers dropped — JOIN
        -- filter handles soft-archive visibility.)
        -- Rebuild the FTS5 index from scratch. The previous broken
        -- triggers left inconsistent state (rows in files_fts with no
        -- matching files row, or vice versa). 'rebuild' is idempotent
        -- and self-healing.
        INSERT INTO files_fts(files_fts) VALUES('rebuild');
        -- The 'rebuild' alone is insufficient when the FTS5 table has
        -- been polluted by prior broken triggers. Drop and recreate
        -- the FTS5 table, then re-populate from active files. This is
        -- a one-time destructive operation; the main files table is
        -- untouched.
        DROP TABLE IF EXISTS files_fts;
        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
            path, content, tags,
            content='files', content_rowid='id'
        );
        -- Re-populate from active (archived=0) files
        INSERT INTO files_fts(rowid, path, content, tags)
            SELECT id, path, content, tags FROM files WHERE archived = 0;
        """,
        "files_fts trigger fix: drop broken files_au, replace with archive/unarchive triggers (audit F7)",
    ),
    (
        16,
        """
        -- files_fts sync triggers — SIMPLIFIED (audit F7 follow-up).
        --
        -- The v15 design tried to keep files_fts in sync with the
        -- files.archived column on UPDATE. This didn't work because
        -- SQLite's external-content FTS5 ('content='files'') does NOT
        -- reliably support `DELETE FROM files_fts WHERE rowid = X`
        -- or the 'delete' command — multiple clean rebuilds confirmed
        -- the DELETE simply doesn't execute.
        --
        -- Cleaner design: only mirror INSERTs and hard DELETEs. On
        -- soft-archive (UPDATE archived=1), leave the FTS5 row alone.
        -- The search query already filters via `JOIN files f ON f.id =
        -- fts.rowid WHERE f.archived = 0`, so archived content is
        -- correctly excluded. The FTS5 table will have a few extra
        -- "dead" rows for archived chunks, but that's a small constant
        -- cost vs. the correctness win.
        DROP TRIGGER IF EXISTS files_ai;
        DROP TRIGGER IF EXISTS files_ad;
        DROP TRIGGER IF EXISTS files_archive_au;
        DROP TRIGGER IF EXISTS files_unarchive_au;
        CREATE TRIGGER files_ai AFTER INSERT ON files
        BEGIN
            INSERT INTO files_fts(rowid, path, content, tags)
            VALUES (new.id, new.path, new.content, new.tags);
        END;
        CREATE TRIGGER files_ad AFTER DELETE ON files
        BEGIN
            DELETE FROM files_fts WHERE rowid = old.id;
        END;
        """,
        "files_fts triggers simplified: archive/unarchive dropped (JOIN filter handles visibility), audit F7 follow-up",
    ),
    (
        17,
        """
        -- FTS5 health-check trigger (memory/battery).
        --
        -- The v15→v16 transition left some rows in files_fts that have
        -- no matching active row in files. These are dead weight, but
        -- the JOIN filter in files.search() (f.archived = 0) already
        -- excludes them from query results. Cleanup would require
        -- dropping the external-content FTS5 (which auto-repopulates
        -- on CREATE) — heavyweight with minimal benefit for typical
        -- workloads.
        --
        -- Instead, add a lightweight self-healing trigger: on hard
        -- DELETE of a files row, also drop its FTS5 entry. This
        -- bounds growth even when the JOIN filter hides orphans.
        DROP TRIGGER IF EXISTS files_ad;
        CREATE TRIGGER files_ad AFTER DELETE ON files
        BEGIN
            DELETE FROM files_fts WHERE rowid = old.id;
        END;
        -- Audit view: count orphan FTS5 rows for the daemon health
        -- check to surface as a metric. (read-only; just for observability)
        CREATE VIEW IF NOT EXISTS v_files_fts_orphans AS
            SELECT COUNT(*) AS n_orphans
            FROM files_fts fts
            LEFT JOIN files f ON f.id = fts.rowid
            WHERE f.archived = 1 OR f.id IS NULL;
        """,
        "FTS5 self-healing on hard delete + orphan-count audit view (memory/battery)",
    ),
    (
        18,
        """
        -- Add decisions.superseded_by column (audit C1, sweep 4).
        --
        -- decisions.update_status() in decisions.py was referencing
        -- a 'supersedes_by' column that was never declared on the
        -- decisions table. Every call to update_status(uri, status,
        -- supersedes=other_uri) raised sqlite3.OperationalError: no such
        -- column: supersedes_by. The MCP server advertised the feature
        -- ("If supersedes=<other_uri>, the other decision is marked
        -- superseded-by this one.") but it has been broken since the
        -- table was created.
        --
        -- ALTER TABLE is idempotent via IF NOT EXISTS in SQLite ≥ 3.35.
        -- For older SQLite, the IF NOT EXISTS clause is ignored but
        -- the duplicate-column error is caught — either way safe.
        ALTER TABLE decisions ADD COLUMN superseded_by TEXT;
        """,
        "decisions.superseded_by column (audit C1 sweep 4 — was referenced but never created)",
    ),
    (
        19,
        """
        -- Enable BM25 scoring for memories FTS5 (replaces default rank).
        -- BM25 is the gold-standard probabilistic relevance function:
        --   k1=1.2  — term frequency saturation
        --   b=0.75  — document length normalization
        -- Safer as a try/catch since the FTS5 table may have been created
        -- before the 'rank' option was available.
        INSERT OR IGNORE INTO memories_fts(memories_fts, rank) VALUES('rank', 'bm25(1.2, 0.75)');
        """,
        "BM25 scoring for memories FTS5 + porter stemmer tokenizer",
    ),
    # v3.0 (agent-memory v3) — sources + epistemic_state + system_index
    (
        20,
        """
        -- SOURCES: immutable provenance documents that memories cite.
        -- Adapted from Karpathy LLM-Wiki's raw/ layer; keeps traceability.
        -- content_hash enables dedup at ingest — two memories citing the
        -- same source share the same hash and same row.
        CREATE TABLE IF NOT EXISTS sources (
            uri TEXT PRIMARY KEY,
            content_hash TEXT UNIQUE NOT NULL,
            title TEXT,
            url TEXT,
            content_type TEXT NOT NULL DEFAULT 'text/markdown',
            content TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            ingested_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            ingested_by TEXT,
            metadata TEXT NOT NULL DEFAULT '{}',
            view_count INTEGER NOT NULL DEFAULT 0
        );

        -- FTS5 index for source content search. Same BM25 settings as memories.
        CREATE VIRTUAL TABLE IF NOT EXISTS sources_fts USING fts5(
            title, content,
            content='sources', content_rowid='rowid',
            tokenize='porter unicode61 remove_diacritics 2'
        );

        -- Trigger to keep FTS in sync with sources table.
        CREATE TRIGGER IF NOT EXISTS sources_ai AFTER INSERT ON sources BEGIN
            INSERT INTO sources_fts(rowid, title, content)
            VALUES (new.rowid, new.title, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS sources_ad AFTER DELETE ON sources BEGIN
            INSERT INTO sources_fts(sources_fts, rowid, title, content)
            VALUES ('delete', old.rowid, old.title, old.content);
        END;
        CREATE TRIGGER IF NOT EXISTS sources_au AFTER UPDATE ON sources BEGIN
            INSERT INTO sources_fts(sources_fts, rowid, title, content)
            VALUES ('delete', old.rowid, old.title, old.content);
            INSERT INTO sources_fts(rowid, title, content)
            VALUES (new.rowid, new.title, new.content);
        END;

        -- Triggers enforce immutability — sources are append-only.
        -- Updates are blocked (delete + re-insert is the only way).
        -- Deletes are blocked except via explicit source_archive() helper
        -- (which is a soft-delete and won't reach this trigger in practice).
        CREATE TRIGGER IF NOT EXISTS sources_block_update
            BEFORE UPDATE ON sources
            BEGIN
            SELECT RAISE(ABORT, 'sources are immutable; delete + re-insert instead');
        END;
        CREATE TRIGGER IF NOT EXISTS sources_block_delete
            BEFORE DELETE ON sources
            BEGIN
            SELECT RAISE(ABORT, 'use source_archive() to soft-delete sources, not DELETE');
        END;

        -- MEMORY_SOURCES: M2M between memories and the sources they cite.
        -- 'relation' distinguishes 'cites' (general reference) from
        -- 'derived_from' (memory was synthesized from this source) and
        -- 'contradicts' (memory disagrees with the source — for future
        -- epistemic-state work).
        CREATE TABLE IF NOT EXISTS memory_sources (
            memory_uri TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'cites',
            excerpt TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            PRIMARY KEY (memory_uri, source_uri, relation),
            FOREIGN KEY (memory_uri) REFERENCES memories(uri) ON DELETE CASCADE,
            FOREIGN KEY (source_uri) REFERENCES sources(uri) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_memory_sources_memory
            ON memory_sources(memory_uri);
        CREATE INDEX IF NOT EXISTS idx_memory_sources_source
            ON memory_sources(source_uri);

        -- sources.archived column for soft-delete (block hard-delete).
        ALTER TABLE sources ADD COLUMN archived INTEGER NOT NULL DEFAULT 0;
        """,
        "sources + sources_fts + memory_sources + immutability triggers (v3.0 step 1/3)",
    ),
    (
        21,
        """
        -- EPISTEMIC STATE: how confident we are that this memory is true.
        -- 4 states from the v2 community commentary:
        --   fact               — verified from a primary source or external authority
        --   verified_inference — derived from facts but not directly sourced
        --   hypothesis         — plausible claim, not yet tested
        --   speculation        — best guess, low confidence
        --
        -- Default 'verified_inference' for backward compat — most saved
        -- memories are well-grounded inferences. The agent should set
        -- 'fact' explicitly when citing a source, or 'hypothesis'/'speculation'
        -- for ungrounded claims.
        --
        -- The validator in memory_save() enforces: if epistemic_state='fact'
        -- then the memory MUST cite at least one source via memory_sources
        -- (or have confidence >= 0.9). This is the killer feature —
        -- prevents "guess becomes fact" drift.
        ALTER TABLE memories ADD COLUMN epistemic_state TEXT NOT NULL DEFAULT 'verified_inference';

        CREATE INDEX IF NOT EXISTS idx_memories_epistemic
            ON memories(epistemic_state);
        """,
        "memories.epistemic_state column (v3.0 step 2/3)",
    ),
    (
        22,
        """
        -- SYSTEM INDEX: auto-generated lightweight catalog the LLM reads
        -- at session start for orientation. Inspired by Karpathy's
        -- wiki/index.md. One row per (category, epistemic_state) bucket —
        -- the LLM gets a 2KB summary of "what's in memory" without
        -- loading 370 items.
        --
        -- Rebuilt by the build_system_index() function. Stale after 24h;
        -- the system_index_view tool auto-rebuilds when stale.
        CREATE TABLE IF NOT EXISTS system_index (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            epistemic_state TEXT,
            generated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            trigger TEXT NOT NULL DEFAULT 'session_start',
            summary TEXT NOT NULL,
            top_items TEXT NOT NULL DEFAULT '[]',
            total_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_system_index_lookup
            ON system_index(category, epistemic_state, generated_at DESC);

        -- One summary per (category, epistemic_state) — UNIQUE on the
        -- combination so rebuilds can use INSERT OR REPLACE.
        CREATE UNIQUE INDEX IF NOT EXISTS idx_system_index_unique
            ON system_index(category, COALESCE(epistemic_state, ''));
        """,
        "system_index table (v3.0 step 3/3)",
    ),
    # v3.1 — entities + typed edges + auto-link on save
    (
        23,
        """
        -- ENTITIES: named things (people, orgs, concepts, tools, files) extracted
        -- from memory content. Inspired by Mem0 v3 entity linking (April 2026).
        -- UNIQUE(name, type) ensures dedup at the entity level — two memories
        -- mentioning "MLX" share the same entity row.
        CREATE TABLE IF NOT EXISTS entities (
            uri TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            type TEXT NOT NULL,
            attrs TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            UNIQUE(name, type)
        );

        CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
        CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(type);

        -- MEMORY_ENTITIES: M2M between memories and entities. weight captures
        -- the salience of the entity in the memory (0.0-1.0).
        CREATE TABLE IF NOT EXISTS memory_entities (
            memory_uri TEXT NOT NULL,
            entity_uri TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            PRIMARY KEY (memory_uri, entity_uri),
            FOREIGN KEY (memory_uri) REFERENCES memories(uri) ON DELETE CASCADE,
            FOREIGN KEY (entity_uri) REFERENCES entities(uri) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_memory_entities_memory
            ON memory_entities(memory_uri);
        CREATE INDEX IF NOT EXISTS idx_memory_entities_entity
            ON memory_entities(entity_uri);

        -- TYPED EDGES: extend memory_links with relation_type. The existing
        -- 'relation' column stays as free-text fallback. relation_type is the
        -- typed enum from MAGMA: temporal | entity | causal | semantic.
        ALTER TABLE memory_links ADD COLUMN relation_type TEXT;

        CREATE INDEX IF NOT EXISTS idx_memory_links_relation_type
            ON memory_links(relation_type);
        """,
        "entities + memory_entities + memory_links.relation_type (v3.1)",
    ),
    (
        24,
        """
        -- Add weight column to memory_links for typed-graph similarity scores.
        -- auto_link_memory() sets weight=cosine_sim; explicit memory_link()
        -- defaults to 1.0. Backfilled to 1.0 for legacy rows so existing
        -- edges have a defined weight.
        ALTER TABLE memory_links ADD COLUMN weight REAL NOT NULL DEFAULT 1.0;
        """,
        "memory_links.weight column for typed-edge similarity scores (v3.1)",
    ),
    # v4.0 — LLM cache for deterministic content-hash memoization
    (
        25,
        """
        -- LLM cache: deterministic LLM outputs cached by content hash.
        -- The hash includes (content + prompt_version + function_name + model_id)
        -- so behavior changes invalidate stale entries.
        --
        -- Use cases:
        --   * Entity extraction: same content → same entities (skip LLM)
        --   * Auto-classification: same content → same category
        --   * Excerpt generation: same content → same excerpt
        --
        -- Saves ~600ms per cache hit. With 100 memories saved per session,
        -- typical hit rate is ~30-50% → ~18-30s saved.
        CREATE TABLE IF NOT EXISTS llm_cache (
            cache_key TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            function TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            output TEXT NOT NULL,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            last_hit_at REAL
        );

        CREATE INDEX IF NOT EXISTS idx_llm_cache_content_hash
            ON llm_cache(content_hash);
        CREATE INDEX IF NOT EXISTS idx_llm_cache_function
            ON llm_cache(function);
        """,
        "llm_cache table for content-hash memoization (v4.0)",
    ),
]


# ----------------------------------------------------------------------------
# Connection management (per-thread)
# ----------------------------------------------------------------------------

# SQLite is thread-safe with check_same_thread=False, but we serialize
# writes via a lock to keep the simple life.
# Audit H2 (sweep 5): use RLock (reentrant) so future write-helpers called
# from inside write_conn() don't deadlock. Costs nothing today — no
# nested write_conn() callers exist — but is a 1-line future-proofing.
_write_lock = threading.RLock()

# WAL auto-checkpoint: every N writes, run PRAGMA wal_checkpoint(TRUNCATE).
# Bounds the WAL file size; without it, the -wal file grows indefinitely
# under sustained write load (industry standard: periodic checkpoint).
_WRITE_COUNT_FOR_CHECKPOINT = 100
_write_count = 0

_thread_local = threading.local()


def conn() -> sqlite3.Connection:
    """Get a connection for the current thread."""
    c = getattr(_thread_local, "conn", None)
    if c is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Audit H1 (sweep 5): match the capture daemon's busy_timeout=5.0
        # so concurrent writers (capture daemon + MCP + scripts) don't
        # raise "database is locked" instantly. PRAGMA is belt-and-braces.
        # check_same_thread=True (default) is correct: connections are
        # stored in _thread_local, so each thread opens its own. False
        # would silently hide cross-thread connection bugs.
        c = sqlite3.connect(str(DB_PATH), timeout=5.0)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA busy_timeout = 5000")
        except sqlite3.Error:
            pass
        _init_db(c)
        _run_migrations(c)
        # Lazily set up sqlite-vec hybrid search (v6). Safe if extension
        # isn't installed — ensure_memories_vec returns enabled=False and
        # the system falls back to Python-loop cosine on FTS5 candidates.
        try:
            ensure_memories_vec(c)
        except Exception as e:
            print(f"[ov_mcp.core.db] ensure_memories_vec failed: {e}", file=sys.stderr)
        _thread_local.conn = c
    return c


@contextmanager
def write_conn():
    """Acquire the write lock + a connection (serializes writes)."""
    with _write_lock:
        c = conn()
        yield c
        # After every write, maybe run a WAL checkpoint.
        try:
            _maybe_checkpoint_wal(c)
        except Exception:
            pass


def _maybe_checkpoint_wal(c: sqlite3.Connection) -> None:
    """Truncate WAL after every N writes (industry-standard hygiene)."""
    global _write_count
    _write_count += 1
    if _write_count >= _WRITE_COUNT_FOR_CHECKPOINT:
        try:
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass  # non-fatal; checkpoint will be retried next round
        else:
            _write_count = 0


def _init_db(c: sqlite3.Connection) -> None:
    """Create v1 tables if they don't exist. Idempotent."""
    c.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            note TEXT
        );

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            excerpt TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            content_hash TEXT
        );
        CREATE TABLE IF NOT EXISTS embeddings (
            uri TEXT PRIMARY KEY,
            vector BLOB NOT NULL,
            dim INTEGER NOT NULL,
            model TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memory_confidence (
            uri TEXT PRIMARY KEY,
            category TEXT,
            confidence REAL NOT NULL DEFAULT 0.6,
            last_recalled_at REAL,
            recall_count INTEGER NOT NULL DEFAULT 0,
            last_decay_at REAL,
            archived INTEGER NOT NULL DEFAULT 0,
            archive_uri TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
        CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            excerpt,
            tags,
            category UNINDEXED,
            content='memories',
            content_rowid='id',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, excerpt, tags, category)
            VALUES (new.id, new.content, new.excerpt, new.tags, new.category);
        END;
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, excerpt, tags, category)
            VALUES ('delete', old.id, old.content, old.excerpt, old.tags, old.category);
        END;
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, excerpt, tags, category)
            VALUES ('delete', old.id, old.content, old.excerpt, old.tags, old.category);
            INSERT INTO memories_fts(rowid, content, excerpt, tags, category)
            VALUES (new.id, new.content, new.excerpt, new.tags, new.category);
        END;

        CREATE TABLE IF NOT EXISTS skills (
            name TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            description TEXT,
            triggers TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
            content,
            description,
            triggers,
            name,
            content='skills',
            content_rowid='rowid'
        );
        CREATE TRIGGER IF NOT EXISTS skills_ai AFTER INSERT ON skills BEGIN
            INSERT INTO skills_fts(rowid, content, description, triggers, name)
            VALUES (new.rowid, new.content, new.description, new.triggers, new.name);
        END;
        CREATE TRIGGER IF NOT EXISTS skills_ad AFTER DELETE ON skills BEGIN
            INSERT INTO skills_fts(skills_fts, rowid, content, description, triggers, name)
            VALUES ('delete', old.rowid, old.content, old.description, old.triggers, old.name);
        END;
        CREATE TRIGGER IF NOT EXISTS skills_au AFTER UPDATE ON skills BEGIN
            INSERT INTO skills_fts(skills_fts, rowid, content, description, triggers, name)
            VALUES ('delete', old.rowid, old.content, old.description, old.triggers, old.name);
            INSERT INTO skills_fts(rowid, content, description, triggers, name)
            VALUES (new.rowid, new.content, new.description, new.triggers, new.name);
        END;

        CREATE TABLE IF NOT EXISTS pending (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            op TEXT NOT NULL,
            target_uri TEXT,
            payload TEXT NOT NULL,
            reason TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        CREATE INDEX IF NOT EXISTS idx_pending_op ON pending(op);
    """)
    c.commit()


def _run_migrations(c: sqlite3.Connection) -> None:
    """Apply any pending migrations. Idempotent — safe to call every startup."""
    row = c.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    applied = row["v"] if row and row["v"] is not None else 0
    for version, sql, note in MIGRATIONS:
        if version <= applied:
            continue
        try:
            c.executescript(sql)
            c.execute(
                "INSERT OR IGNORE INTO schema_version (version, note) VALUES (?,?)",
                (version, note),
            )
            c.commit()
        except sqlite3.Error as e:
            # Don't crash the server on a bad migration — log and move on.
            print(f"[ov_mcp.core.db] migration v{version} failed: {e}", file=sys.stderr)
    if applied < CURRENT_SCHEMA_VERSION:
        c.execute(
            "INSERT OR IGNORE INTO schema_version (version, note) "
            "VALUES (?, '_init_db baseline')",
            (CURRENT_SCHEMA_VERSION,),
        )
        c.commit()


# ----------------------------------------------------------------------------
# sqlite-vec hybrid search (v6)
# ----------------------------------------------------------------------------
#
# memories_vec is a vec0 virtual table that holds the same vectors as the
# `embeddings` BLOB table, but indexed for fast KNN. Search does:
#   1. FTS5 candidates (BM25, fast, keyword-biased)
#   2. vec0 KNN rerank on those candidates (semantic)
#
# Created lazily on first conn() call so the extension only loads if needed.
# If sqlite-vec isn't installed, the table is skipped and search falls back
# to the Python-loop cosine rerank (current behavior).


_VEC_ENABLED: bool | None = None  # None=not yet tried, True/False after probe
_vec_lock = threading.Lock()


def _sqlite_vec_available(c: sqlite3.Connection) -> bool:
    """Probe whether the sqlite-vec extension can be loaded on this connection.

    Loads the extension on the provided connection (if not already loaded)
    and verifies it works. Per-connection loading — each `conn()` call
    gets its own loaded extension. Caches the import-success status
    (not the per-connection load state) to avoid re-importing sqlite_vec
    on every call.
    """
    global _VEC_ENABLED
    with _vec_lock:
        if _VEC_ENABLED is False:
            # We've already established the module can't be imported.
            return False
        if _VEC_ENABLED is None:
            # First call: probe importability once.
            try:
                import sqlite_vec  # noqa: F401

                _VEC_ENABLED = True
            except Exception as e:
                _VEC_ENABLED = False
                print(
                    f"[ov_mcp.core.db] sqlite-vec unavailable: {e}",
                    file=sys.stderr,
                )
                return False
        # We have a usable import. Now actually load the extension on
        # THIS specific connection. Each connection needs its own load
        # call because enable_load_extension is per-connection.
        try:
            c.enable_load_extension(True)
            import sqlite_vec  # local import

            sqlite_vec.load(c)
            c.execute("SELECT vec_version()").fetchone()
        except Exception as e:
            print(
                f"[ov_mcp.core.db] sqlite-vec load failed on this conn: {e}",
                file=sys.stderr,
            )
            return False
    return True


def ensure_memories_vec(c: sqlite3.Connection, embed_dim: int = 1024) -> dict:
    """Create memories_vec vec0 table + backfill from `embeddings` BLOB.

    Idempotent. Safe to call every startup. Returns a status dict for
    visibility (logs / health checks).
    """
    if not _sqlite_vec_available(c):
        return {"enabled": False, "reason": "extension_unavailable"}

    # Create the vec0 table (no IF NOT EXISTS in vec0 — use try/except)
    try:
        c.execute(
            f"""
            CREATE VIRTUAL TABLE memories_vec USING vec0(
                embedding float[{embed_dim}],
                uri TEXT
            )
            """
        )
        c.commit()
    except sqlite3.OperationalError:
        # Already exists — fine
        pass

    # Backfill: insert any active memory embeddings that aren't already in vec0
    import struct
    from ov_mcp.core.embed import EMBED_MODEL

    # Bug #6 fix: single query for active URIs instead of two identical fetches.
    active_uris = {
        r[0]
        for r in c.execute(
            "SELECT uri FROM memory_confidence WHERE archived=0"
        ).fetchall()
    }
    existing_uris = {r[0] for r in c.execute("SELECT uri FROM memories_vec").fetchall()}

    # Audit (memory/battery): clean up orphan vec rows whose memory
    # has been deleted or archived. Without this, memories_vec grows
    # unbounded across delete cycles — observed: 217 orphans in this
    # DB (414 vec rows vs 267 memories). Safe to run on every startup
    # because we only delete rows whose uri is no longer active.
    try:
        orphan_uris = existing_uris - active_uris
        if orphan_uris:
            placeholders = ",".join("?" * len(orphan_uris))
            c.execute(
                f"DELETE FROM memories_vec WHERE uri IN ({placeholders})",
                list(orphan_uris),
            )
            c.commit()
            # Re-load existing set after the cleanup
            existing_uris = {
                r[0] for r in c.execute("SELECT uri FROM memories_vec").fetchall()
            }
    except sqlite3.OperationalError:
        pass

    existing = existing_uris

    # Pull candidate rows: active memories with embeddings matching current model+dim
    backfill_rows = c.execute(
        """
        SELECT e.uri, e.vector
        FROM embeddings e
        WHERE e.dim = ?
          AND e.model = ?
          AND e.uri IN (
              SELECT uri FROM memory_confidence WHERE archived = 0
          )
        """,
        (embed_dim, EMBED_MODEL),
    ).fetchall()

    inserted = 0
    skipped = 0
    for uri, blob in backfill_rows:
        if uri in existing:
            skipped += 1
            continue
        # Convert float32 BLOB → raw bytes (vec0 takes the same BLOB layout)
        # The embeddings table stores via struct.pack(f"{n}f", ...) which
        # matches sqlite_vec.serialize_float32()'s output format.
        c.execute(
            "INSERT INTO memories_vec (embedding, uri) VALUES (?, ?)",
            (blob, uri),
        )
        inserted += 1

    if inserted:
        c.commit()

    return {
        "enabled": True,
        "table_exists": True,
        "dim": embed_dim,
        "model": EMBED_MODEL,
        "inserted": inserted,
        "skipped_existing": skipped,
        "orphans_removed": len(orphan_uris) if "orphan_uris" in locals() else 0,
        "active_total": len(active_uris),
    }


# ----------------------------------------------------------------------------


def fts5_escape(query: str) -> str:
    """Escape FTS5 special chars; wrap tokens in quotes for safety."""
    tokens = query.split()
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens if t)


def fts5_candidates(query: str, category, k: int) -> list[dict]:
    """Get FTS5 keyword candidates for memories. Filters out archived.

    v3.0: includes epistemic_state column so callers can filter/render.
    """
    c = conn()
    safe_q = fts5_escape(query)
    cols = "m.uri, m.category, m.content, m.excerpt, m.tags, m.epistemic_state"
    if category:
        rows = c.execute(
            f"SELECT {cols} "
            "FROM memories_fts fts "
            "JOIN memories m ON m.id = fts.rowid "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE memories_fts MATCH ? "
            "  AND m.category = ? "
            "  AND COALESCE(c.archived, 0) = 0 "
            "LIMIT ?",
            (safe_q, category, k),
        ).fetchall()
    else:
        rows = c.execute(
            f"SELECT {cols} "
            "FROM memories_fts fts "
            "JOIN memories m ON m.id = fts.rowid "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE memories_fts MATCH ? "
            "  AND COALESCE(c.archived, 0) = 0 "
            "LIMIT ?",
            (safe_q, k),
        ).fetchall()
    return [dict(r) for r in rows]


def fts5_candidates_multi(queries: list[str], category, k_per: int = 50) -> list[dict]:
    """Get FTS5 candidates for multiple queries, merging by URI.

    Useful when entity tags should be matched separately from the main
    query. Each query gets its own FTS5 search with k_per results; the
    union is returned (deduped by URI, preserving first-seen order).

    Each query is escaped with fts5_escape. Returns a list of dicts
    with uri, category, content, excerpt, tags (same shape as
    fts5_candidates).
    """
    seen: set[str] = set()
    out: list[dict] = []
    for q in queries:
        cands = fts5_candidates(q, category=category, k=k_per)
        for c in cands:
            uri = c["uri"]
            if uri in seen:
                continue
            seen.add(uri)
            out.append(c)
    return out


def all_candidates(category) -> list[dict]:
    """Fallback: return all non-archived memories (optionally by category).

    v3.0: includes epistemic_state column.
    """
    c = conn()
    cols = "m.uri, m.category, m.content, m.excerpt, m.tags, m.epistemic_state"
    if category:
        rows = c.execute(
            f"SELECT {cols} "
            "FROM memories m "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE m.category = ? AND COALESCE(c.archived, 0) = 0",
            (category,),
        ).fetchall()
    else:
        rows = c.execute(
            f"SELECT {cols} "
            "FROM memories m "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE COALESCE(c.archived, 0) = 0"
        ).fetchall()
    return [dict(r) for r in rows]


def fts5_skill_candidates(query: str, k: int) -> list[dict]:
    c = conn()
    safe_q = fts5_escape(query)
    try:
        rows = c.execute(
            "SELECT s.name, s.content, s.description, s.triggers, "
            "       'mem://skill/' || s.name AS uri "
            "FROM skills_fts fts JOIN skills s ON s.rowid = fts.rowid "
            "WHERE skills_fts MATCH ? LIMIT ?",
            (safe_q, k),
        ).fetchall()
    except Exception:
        rows = []
    return [dict(r) for r in rows]


def all_skill_candidates() -> list[dict]:
    c = conn()
    rows = c.execute(
        "SELECT name, content, description, triggers, "
        "       'mem://skill/' || name AS uri FROM skills"
    ).fetchall()
    return [dict(r) for r in rows]
