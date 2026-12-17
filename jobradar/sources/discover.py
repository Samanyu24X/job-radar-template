"""`jobradar discover` — resolve companies.yaml names to real board slugs.

Why this classifies instead of just matching: slug guessing generates short candidates, and
a short candidate can hit a *different* company's board. While building this, "Applied
Intuition" resolved to the Ashby board `applied` with 336 jobs — which turned out to be
correct (Sunnyvale titles), but was indistinguishable from a false positive without looking.

So every hit gets a confidence:

  confident  — an explicit `slug:` from companies.yaml, or the board's own company name
               matches the configured name
  ambiguous  — a shortened/first-word candidate matched; the report prints the job count and
               three sample title+location pairs as evidence to judge by
  not_found  — nothing responded

Ambiguous boards are *used* but re-flagged on every run until marked
`verified_by_user: true` in data/boards.json. Flagging beats dropping: a real board that
looks odd is still a real board.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..config import Company
from ..models import normalize_company
from .ashby import AshbySource
from .base import HttpClient
from .greenhouse import GreenhouseSource
from .lever import LeverSource

#: Probe order. Greenhouse and Lever are case-insensitive; Ashby is not.
_PROBERS = (
    ("greenhouse", GreenhouseSource.board_exists),
    ("lever", LeverSource.board_exists),
    ("ashby", AshbySource.board_exists),
)


class Confidence:
    CONFIDENT = "confident"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"


@dataclass
class BoardMatch:
    company: str
    ats: str | None = None
    slug: str | None = None
    job_count: int = 0
    confidence: str = Confidence.NOT_FOUND
    evidence: list[str] = field(default_factory=list)
    candidates_tried: list[str] = field(default_factory=list)
    verified_by_user: bool = False
    note: str = ""

    @property
    def found(self) -> bool:
        return self.confidence != Confidence.NOT_FOUND


def slug_candidates(name: str, explicit: str | None = None) -> list[str]:
    """Generate slug candidates, best first.

    An explicit slug always comes first and, if it works, yields `confident`. The rest are
    guesses: "Figure AI" -> figureai, figure-ai, figure; "Anysphere (Cursor)" also tries
    cursor, since the parenthetical is often the real brand.
    """
    out: list[str] = []

    def add(value: str | None) -> None:
        if value and value not in out:
            out.append(value)

    add(explicit)

    paren = re.findall(r"\(([^)]*)\)", name)
    base = re.sub(r"\([^)]*\)", " ", name).strip()

    def variants(text: str) -> list[str]:
        low = text.lower().strip()
        if not low:
            return []
        compact = re.sub(r"[^a-z0-9]", "", low)
        hyphen = re.sub(r"[^a-z0-9]+", "-", low).strip("-")
        words = [w for w in re.split(r"[^a-z0-9]+", low) if w]
        first = words[0] if words else ""
        # Drop a trailing corporate/descriptor word: "Figure AI" -> "figure"
        trimmed = ""
        if len(words) > 1 and words[-1] in {
            "ai", "inc", "labs", "lab", "technologies", "technology", "robotics",
            "health", "corporation", "corp", "sciences", "company", "co", "systems",
        }:
            trimmed = "".join(words[:-1])
        return [v for v in (compact, hyphen, trimmed, first) if v]

    for v in variants(base):
        add(v)
    for p in paren:
        for v in variants(p):
            add(v)
    return out


def _ashby_case_variants(slug: str) -> list[str]:
    """Ashby slugs are case-sensitive, so try the plausible casings."""
    words = [w for w in re.split(r"[^a-z0-9]+", slug.lower()) if w]
    out = [slug, slug.lower(), slug.capitalize()]
    if words:
        out.append("".join(w.capitalize() for w in words))
    seen: list[str] = []
    for v in out:
        if v and v not in seen:
            seen.append(v)
    return seen


def _summarize(ats: str, samples: list[dict]) -> list[str]:
    """Three "title — location" lines, as evidence for judging an ambiguous match."""
    lines: list[str] = []
    for s in samples[:3]:
        if not isinstance(s, dict):
            continue
        if ats == "greenhouse":
            title = s.get("title") or ""
            loc = (s.get("location") or {})
            loc_name = loc.get("name") if isinstance(loc, dict) else str(loc or "")
        elif ats == "lever":
            title = s.get("text") or ""
            cats = s.get("categories") or {}
            loc_name = cats.get("location") if isinstance(cats, dict) else ""
        else:
            title = s.get("title") or ""
            loc_name = s.get("location") or ""
        if title:
            lines.append(f"{title} — {loc_name or 'location unknown'}")
    return lines


def _board_company_name(ats: str, samples: list[dict]) -> str:
    """The company name the board itself reports (Greenhouse only; others omit it)."""
    for s in samples:
        if isinstance(s, dict) and ats == "greenhouse" and s.get("company_name"):
            return str(s["company_name"])
    return ""


def _names_match(configured: str, board_name: str, slug: str) -> bool:
    """Whether a hit plausibly belongs to the configured company."""
    cfg = normalize_company(configured).replace(" ", "")
    if board_name:
        board = normalize_company(board_name).replace(" ", "")
        if board and (board == cfg or board in cfg or cfg in board):
            return True
    slug_norm = re.sub(r"[^a-z0-9]", "", slug.lower())
    full = re.sub(r"[^a-z0-9]", "", configured.lower())
    # A slug that reproduces the whole configured name is trustworthy;
    # a truncation of it ("applied" for "appliedintuition") is not.
    return bool(slug_norm) and slug_norm == full


def discover_company(company: Company, client: HttpClient) -> BoardMatch:
    """Probe one company across Greenhouse -> Lever -> Ashby."""
    match = BoardMatch(company=company.name)

    if not company.uses_public_board:
        match.note = "ats: other — no public board; covered by JSearch"
        return match

    candidates = slug_candidates(company.name, company.slug)
    match.candidates_tried = list(candidates)

    # If companies.yaml pins an ATS, only probe that one.
    probers = [
        (name, fn) for name, fn in _PROBERS
        if company.ats is None or company.ats == name
    ]

    for candidate in candidates:
        for ats, probe in probers:
            variants = _ashby_case_variants(candidate) if ats == "ashby" else [candidate]
            for variant in variants:
                exists, count, samples = probe(client, variant)
                if not exists:
                    continue
                # An empty board is a real board with nothing open; record it but don't
                # treat it as proof the slug is right.
                board_name = _board_company_name(ats, samples)
                explicit_hit = bool(company.slug) and variant == company.slug
                confident = explicit_hit or _names_match(
                    company.name, board_name, variant
                )
                match.ats = ats
                match.slug = variant
                match.job_count = count
                match.evidence = _summarize(ats, samples)
                match.confidence = (
                    Confidence.CONFIDENT if confident else Confidence.AMBIGUOUS
                )
                if not confident:
                    match.note = (
                        f"matched on guessed slug {variant!r}; "
                        f"confirm this is really {company.name}"
                    )
                if count == 0:
                    match.note = (match.note + " · board is empty right now").strip(" ·")
                return match
    return match


def discover_all(
    companies: list[Company],
    client: HttpClient | None = None,
    *,
    progress: bool = True,
) -> list[BoardMatch]:
    own_client = client is None
    client = client or HttpClient()
    try:
        results: list[BoardMatch] = []
        targets = [c for c in companies if c.uses_public_board]
        for i, company in enumerate(companies, 1):
            if progress and company.uses_public_board:
                done = sum(1 for r in results if r.found)
                print(
                    f"  [{i:>3}/{len(companies)}] probing {company.name:<28} "
                    f"({done} found so far)",
                    flush=True,
                )
            results.append(discover_company(company, client))
        _ = targets
        return results
    finally:
        if own_client:
            client.close()


# ------------------------------------------------------------------ persistence

def save_boards(matches: list[BoardMatch], path: Path) -> None:
    """Write data/boards.json, preserving `verified_by_user` flags from a previous run."""
    previous: dict[str, dict] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text())
            for entry in existing.get("boards", []):
                previous[entry.get("company", "")] = entry
        except (json.JSONDecodeError, OSError):
            pass

    boards = []
    for m in matches:
        if not m.found:
            continue
        prior = previous.get(m.company, {})
        boards.append(
            {
                "company": m.company,
                "ats": m.ats,
                "slug": m.slug,
                "job_count": m.job_count,
                "confidence": m.confidence,
                "evidence": m.evidence,
                "verified_by_user": bool(prior.get("verified_by_user", False)),
                "note": m.note,
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "boards": sorted(boards, key=lambda b: b["company"].lower()),
        "not_found": sorted(m.company for m in matches if not m.found and not m.note),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_boards(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text()).get("boards", [])
    except (json.JSONDecodeError, OSError):
        return []


def format_report(matches: list[BoardMatch]) -> str:
    """The grouped human report printed by `jobradar discover`."""
    confident = [m for m in matches if m.confidence == Confidence.CONFIDENT]
    ambiguous = [m for m in matches if m.confidence == Confidence.AMBIGUOUS]
    missing = [m for m in matches if not m.found and not m.note]
    skipped = [m for m in matches if not m.found and m.note]

    lines: list[str] = ["", "=" * 72, "DISCOVER REPORT", "=" * 72]

    lines.append(f"\nFOUND — confident ({len(confident)})")
    for m in sorted(confident, key=lambda x: x.company.lower()):
        lines.append(f"  ✓ {m.company:<30} {m.ats:<11} {m.slug:<24} {m.job_count:>4} jobs")

    if ambiguous:
        lines.append(
            f"\nFOUND — ambiguous ({len(ambiguous)}) — these are USED but need your eyes."
        )
        lines.append("  Check the sample roles look like the right company.")
        for m in sorted(ambiguous, key=lambda x: x.company.lower()):
            lines.append(
                f"  ? {m.company:<30} {m.ats:<11} {m.slug:<24} {m.job_count:>4} jobs"
            )
            for line in m.evidence:
                lines.append(f"      · {line}")

    if missing:
        lines.append(f"\nNOT FOUND ({len(missing)}) — add a `slug:` by hand, or set `ats: other`")
        for m in sorted(missing, key=lambda x: x.company.lower()):
            tried = ", ".join(m.candidates_tried[:4])
            lines.append(f"  ✗ {m.company:<30} tried: {tried}")

    if skipped:
        lines.append(
            f"\nSKIPPED ({len(skipped)}) — `ats: other`: no public board, covered by JSearch"
        )
        lines.append("  " + ", ".join(sorted(m.company for m in skipped)))

    total_targets = len([m for m in matches if not m.note or m.found])
    found = len(confident) + len(ambiguous)
    lines.append("")
    lines.append("-" * 72)
    lines.append(
        f"{found}/{total_targets} boards resolved · "
        f"{len(ambiguous)} need review · {len(missing)} to fix by hand"
    )
    if ambiguous:
        lines.append(
            "To silence a reviewed board, set \"verified_by_user\": true in data/boards.json."
        )
    lines.append("")
    return "\n".join(lines)
