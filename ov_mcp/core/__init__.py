"""Foundational infrastructure: db connections, embedding, normalization.

These modules are imported by the system modules. They hold the module-level
state (DB connection per thread, embedding worker, LRU cache) and are
the only place that touches SQLite + MLX directly.
"""
