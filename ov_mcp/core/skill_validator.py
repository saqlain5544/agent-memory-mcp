"""Skills spec v2 validator.

Layered validation:
  1. validate_claude_protocol  — Claude's protocol (kebab-case name, use-when hint,
                                  trigger keyword list). Renamed/copied from the
                                  original test file so it can be called from
                                  production code.
  2. validate_v2_lengths       — agentic-engineering length caps (8000 chars body,
                                  200 lines, 3-10 triggers).
  3. validate_v2_structure     — soft warnings (sections, heading, action verb,
                                  version field).

Hard-reject (errors) and soft-warn (warnings) are returned as separate
lists so the caller can decide the UX. Production code (skill_create)
should ROLLBACK on errors and SURFACE warnings to the agent.

The split between frontmatter (dict) and body (str) is preserved
because that's how SKILL.md files are structured on disk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

# ── Length policy (skills spec v2) ─────────────────────────────────────
MAX_NAME_LEN = 80
MIN_NAME_LEN = 3
MIN_DESCRIPTION_LEN = 30
MAX_DESCRIPTION_LEN = 500
RECOMMENDED_DESCRIPTION_MIN = 50
MIN_BODY_CHARS = 100
MAX_BODY_CHARS = 8000  # ~2000 tokens; hard cap
MAX_BODY_LINES = 200
MIN_TRIGGERS = 3
MAX_TRIGGERS = 10
RECOMMENDED_TRIGGERS_MAX = 7

# ── Kebab-case / snake-case name regex ──────────────────────────────────
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9\-_/]{0,79}")

# ── Use-when hint patterns ──────────────────────────────────────────────
_USE_WHEN_PATTERNS = [
    r"\buse when\b",
    r"\buse this\b",
    r"\brun this when\b",
    r"\binvoke when\b",
    r"\bload when\b",
]
# Common action-verb prefixes for the soft-warn rule
_ACTION_VERBS = {
    "add",
    "build",
    "check",
    "clean",
    "commit",
    "create",
    "debug",
    "deploy",
    "edit",
    "find",
    "fix",
    "format",
    "generate",
    "install",
    "list",
    "make",
    "migrate",
    "monitor",
    "open",
    "parse",
    "publish",
    "push",
    "rebuild",
    "refactor",
    "remove",
    "reset",
    "restart",
    "review",
    "run",
    "search",
    "setup",
    "start",
    "stop",
    "test",
    "track",
    "update",
    "upgrade",
    "verify",
    "write",
}


@dataclass
class SkillProtocolError:
    """A single protocol violation found in a skill file."""

    severity: str  # "error" (hard reject) | "warning" (soft warn)
    rule: str  # short rule name e.g. "missing_triggers"
    message: str  # human-readable explanation

    def __repr__(self) -> str:
        return f"[{self.severity.upper()}] {self.rule}: {self.message}"


# ── Claude protocol (frontmatter shape) ────────────────────────────────
def validate_claude_protocol(
    frontmatter: dict, body: str
) -> Tuple[List[SkillProtocolError], List[SkillProtocolError]]:
    """Validate a skill file's frontmatter+body against Claude's spec.

    Returns (errors, warnings). Empty errors list means protocol-compliant.

    Rules enforced:
      - Required: name, description, non-empty body
      - Name: kebab-case (lowercase alphanumeric + dash/underscore), 3-80 chars
      - Description: 30-500 chars
      - WHEN-TO-USE hint (either form):
          * "Use when ..." / "Use this ..." embedded in description, OR
          * `when_to_use:` as a separate frontmatter field
      - TRIGGERS keyword list (recommended):
          * "Triggers: kw1, kw2, kw3" in description, OR
          * `triggers:` as a separate frontmatter field (list)
      - Body: non-empty markdown, preferably starting with # heading
    """
    errors: list[SkillProtocolError] = []
    warnings: list[SkillProtocolError] = []

    # ── Required fields ────────────────────────────────────────────────
    name = frontmatter.get("name")
    if not name or not isinstance(name, str):
        errors.append(
            SkillProtocolError(
                "error",
                "missing_name",
                "frontmatter must include `name:` field (kebab-case identifier)",
            )
        )
        return errors, warnings  # can't continue without name

    description = frontmatter.get("description")
    if not description or not isinstance(description, str):
        errors.append(
            SkillProtocolError(
                "error",
                "missing_description",
                "frontmatter must include `description:` field",
            )
        )

    if not body or not body.strip():
        errors.append(
            SkillProtocolError(
                "error",
                "empty_body",
                "skill body is empty — skills must have procedural content",
            )
        )

    # ── Name format ────────────────────────────────────────────────────
    if not _NAME_RE.fullmatch(str(name)):
        errors.append(
            SkillProtocolError(
                "error",
                "invalid_name",
                f"name {name!r} must be lowercase alphanumeric (dashes/underscores ok)",
            )
        )
    if len(str(name)) > MAX_NAME_LEN:
        errors.append(
            SkillProtocolError(
                "error",
                "name_too_long",
                f"name length {len(name)} exceeds {MAX_NAME_LEN} chars",
            )
        )

    # ── When-to-use hint: form 1 (embedded) or form 2 (separate field) ──
    has_use_when = False
    has_triggers = False

    if isinstance(description, str):
        if len(description) < MIN_DESCRIPTION_LEN:
            errors.append(
                SkillProtocolError(
                    "error",
                    "description_too_short",
                    f"description is {len(description)} chars; Claude spec recommends "
                    f"≥{MIN_DESCRIPTION_LEN} chars so the agent knows WHEN to invoke",
                )
            )
        if len(description) > MAX_DESCRIPTION_LEN:
            errors.append(
                SkillProtocolError(
                    "error",
                    "description_too_long",
                    f"description is {len(description)} chars; max {MAX_DESCRIPTION_LEN}",
                )
            )

        # Form 1: "Use when ..." hint embedded in description
        if any(re.search(p, description, re.IGNORECASE) for p in _USE_WHEN_PATTERNS):
            has_use_when = True

        # Form 1: triggers embedded in description
        if re.search(r"\b[Tt]riggers?\b\s*:", description):
            has_triggers = True

    # Form 2: separate `when_to_use:` field
    when_to_use = frontmatter.get("when_to_use")
    if when_to_use and isinstance(when_to_use, str) and len(when_to_use.strip()) > 5:
        has_use_when = True

    # Form 2: separate `triggers:` field (list or string)
    triggers = frontmatter.get("triggers")
    if triggers:
        if isinstance(triggers, list) and len(triggers) > 0:
            has_triggers = True
        elif isinstance(triggers, str) and triggers.strip():
            has_triggers = True

    if not has_use_when:
        errors.append(
            SkillProtocolError(
                "error",
                "missing_use_when_hint",
                'skill must include a "Use when ..." hint in description OR a '
                "`when_to_use:` field, so the agent knows when to invoke "
                "(Claude spec requirement)",
            )
        )

    if not has_triggers:
        warnings.append(
            SkillProtocolError(
                "warning",
                "missing_triggers_list",
                'skill should include "Triggers: kw1, kw2, kw3" in description '
                "OR a `triggers:` list (strongly recommended for trigger matching)",
            )
        )

    # ── Body sanity ────────────────────────────────────────────────────
    if body and not body.strip().startswith("#"):
        warnings.append(
            SkillProtocolError(
                "warning",
                "body_no_heading",
                "skill body should start with a markdown heading (# Title)",
            )
        )

    return errors, warnings


# ── v2 length policy (hard caps) ───────────────────────────────────────
def validate_v2_lengths(
    name: str,
    description: str,
    body: str,
    triggers: list,
    requires: Optional[list] = None,
) -> List[SkillProtocolError]:
    """Hard-reject rules from skills spec v2.

    These run AFTER validate_claude_protocol. Returns errors only (no warnings);
    callers should ROLLBACK the save on any error.
    """
    errors: list[SkillProtocolError] = []

    # Body length caps
    body_chars = len(body or "")
    body_lines = (body or "").count("\n") + 1
    if body_chars > MAX_BODY_CHARS:
        errors.append(
            SkillProtocolError(
                "error",
                "body_too_long",
                f"body is {body_chars} chars; max {MAX_BODY_CHARS} chars "
                f"(≈{MAX_BODY_CHARS // 4} tokens — skills load into context)",
            )
        )
    if body_lines > MAX_BODY_LINES:
        errors.append(
            SkillProtocolError(
                "error",
                "body_too_many_lines",
                f"body is {body_lines} lines; max {MAX_BODY_LINES} lines",
            )
        )
    if body_chars < MIN_BODY_CHARS:
        # Claude's spec already requires non-empty body; this catches trivially
        # short "skills" that don't really teach anything.
        errors.append(
            SkillProtocolError(
                "error",
                "body_too_short",
                f"body is {body_chars} chars; min {MIN_BODY_CHARS} chars "
                f"(a skill should teach something substantive)",
            )
        )

    # Trigger count
    if not isinstance(triggers, list):
        triggers = []
    if len(triggers) < MIN_TRIGGERS:
        errors.append(
            SkillProtocolError(
                "error",
                "too_few_triggers",
                f"only {len(triggers)} triggers; min {MIN_TRIGGERS} "
                f"(fewer triggers = brittle auto-match)",
            )
        )
    if len(triggers) > MAX_TRIGGERS:
        errors.append(
            SkillProtocolError(
                "error",
                "too_many_triggers",
                f"{len(triggers)} triggers; max {MAX_TRIGGERS} "
                f"(more triggers = generic noise)",
            )
        )

    # requires count
    if requires is not None and len(requires) > 10:
        errors.append(
            SkillProtocolError(
                "error",
                "too_many_requires",
                f"{len(requires)} required skills; max 10 "
                f"(deep dependency chains are a code smell)",
            )
        )

    return errors


# ── v2 structure (soft warnings) ───────────────────────────────────────
def validate_v2_structure(
    name: str,
    description: str,
    body: str,
    version: Optional[str] = None,
) -> List[SkillProtocolError]:
    """Soft-warn rules. Caller surfaces these to the agent; save proceeds."""
    warnings: list[SkillProtocolError] = []

    # Description too short (Claude says ≥30; v2 recommends ≥50)
    if 30 <= len(description) < RECOMMENDED_DESCRIPTION_MIN:
        warnings.append(
            SkillProtocolError(
                "warning",
                "description_awkward",
                f"description is {len(description)} chars; recommended ≥{RECOMMENDED_DESCRIPTION_MIN} "
                f"for richer agent matching",
            )
        )

    # Body structure
    if body:
        if not re.search(r"^##\s+When to use", body, re.MULTILINE | re.IGNORECASE):
            warnings.append(
                SkillProtocolError(
                    "warning",
                    "body_no_when_section",
                    "body has no '## When to use' section — agents use this for matching",
                )
            )
        if not re.search(r"^##\s+Steps", body, re.MULTILINE | re.IGNORECASE):
            warnings.append(
                SkillProtocolError(
                    "warning",
                    "body_no_steps_section",
                    "body has no '## Steps' section — skills are procedures, "
                    "should have explicit steps",
                )
            )

    # Name starts with an action verb
    if name:
        first_segment = name.split("-", 1)[0].split("_", 1)[0].split("/", 1)[0]
        if first_segment and first_segment.lower() not in _ACTION_VERBS:
            warnings.append(
                SkillProtocolError(
                    "warning",
                    "name_no_action_verb",
                    f"name '{name}' doesn't start with a verb "
                    f"(e.g. deploy-, reset-, debug-, add-) — agent-suggested convention",
                )
            )

    # Missing version field
    if not version:
        warnings.append(
            SkillProtocolError(
                "warning",
                "missing_version",
                "no `version:` field — recommended for lifecycle tracking",
            )
        )

    return warnings


# ── Combined entry point ────────────────────────────────────────────────
def validate_skill_v2(
    *,
    name: str,
    description: str,
    body: str,
    triggers: list,
    when_to_use: Optional[str] = None,
    version: Optional[str] = None,
    requires: Optional[list] = None,
    deprecated: bool = False,
    is_create: bool = True,
) -> Tuple[List[SkillProtocolError], List[SkillProtocolError]]:
    """Combined v2 validator. Returns (errors, warnings).

    For skill_create, also rejects deprecated=True (you can't create
    something already deprecated — use skill_create on the successor).
    """
    # ── Layer 1: Claude protocol via synthetic frontmatter ──
    fm = {
        "name": name,
        "description": description,
        "triggers": triggers,
    }
    if when_to_use:
        fm["when_to_use"] = when_to_use
    errors, warnings = validate_claude_protocol(fm, body)

    # ── Layer 2: v2 length hard caps ──
    errors.extend(validate_v2_lengths(name, description, body, triggers, requires))

    # ── Layer 3: v2 structure soft warnings ──
    warnings.extend(validate_v2_structure(name, description, body, version))

    # ── Layer 4: create-only rules ──
    if is_create and deprecated:
        errors.append(
            SkillProtocolError(
                "error",
                "cannot_create_deprecated",
                "cannot create a skill with deprecated=true — create the successor "
                "and mark this one deprecated via update",
            )
        )

    return errors, warnings
