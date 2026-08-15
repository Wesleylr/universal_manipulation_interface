#!/usr/bin/env python3
"""Summarize Codex token usage for sessions belonging to a project."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
)


@dataclass
class SessionUsage:
    session_id: str
    started_at: str
    updated_at: str
    cwd: str
    log_file: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0


def find_project_root(start: Path) -> Path:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return current


def default_sessions_dir() -> Path:
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home:
        return Path(codex_home).expanduser() / "sessions"
    return Path.home() / ".codex" / "sessions"


def is_in_project(cwd: str, project: Path) -> bool:
    try:
        Path(cwd).expanduser().resolve().relative_to(project)
    except (OSError, ValueError):
        return False
    return True


def integer_usage(raw_usage: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for field in TOKEN_FIELDS:
        value = raw_usage.get(field, 0)
        result[field] = value if isinstance(value, int) and value >= 0 else 0
    return result


def read_session(log_file: Path, project: Path) -> tuple[SessionUsage | None, int]:
    metadata: dict[str, Any] | None = None
    latest_usage: dict[str, int] | None = None
    latest_timestamp = ""
    malformed_lines = 0

    try:
        with log_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    malformed_lines += 1
                    continue

                payload = record.get("payload")
                if not isinstance(payload, dict):
                    continue

                if record.get("type") == "session_meta" and metadata is None:
                    metadata = payload
                    continue

                if payload.get("type") != "token_count":
                    continue
                info = payload.get("info")
                raw_usage = info.get("total_token_usage") if isinstance(info, dict) else None
                if isinstance(raw_usage, dict):
                    latest_usage = integer_usage(raw_usage)
                    latest_timestamp = str(record.get("timestamp", ""))
    except OSError as error:
        print(f"warning: cannot read {log_file}: {error}", file=sys.stderr)
        return None, malformed_lines

    if metadata is None or latest_usage is None:
        return None, malformed_lines

    cwd = metadata.get("cwd")
    if not isinstance(cwd, str) or not is_in_project(cwd, project):
        return None, malformed_lines

    session_id = metadata.get("session_id") or metadata.get("id") or log_file.stem
    session = SessionUsage(
        session_id=str(session_id),
        started_at=str(metadata.get("timestamp", "")),
        updated_at=latest_timestamp,
        cwd=cwd,
        log_file=str(log_file),
        **latest_usage,
    )
    return session, malformed_lines


def collect_sessions(sessions_dir: Path, project: Path) -> tuple[list[SessionUsage], int, int]:
    sessions_by_id: dict[str, SessionUsage] = {}
    scanned_files = 0
    malformed_lines = 0

    for log_file in sorted(sessions_dir.rglob("*.jsonl")):
        scanned_files += 1
        session, bad_lines = read_session(log_file, project)
        malformed_lines += bad_lines
        if session is None:
            continue

        previous = sessions_by_id.get(session.session_id)
        if previous is None or (session.updated_at, session.total_tokens) > (
            previous.updated_at,
            previous.total_tokens,
        ):
            sessions_by_id[session.session_id] = session

    sessions = sorted(
        sessions_by_id.values(), key=lambda session: (session.started_at, session.session_id)
    )
    return sessions, scanned_files, malformed_lines


def sum_fields(sessions: Iterable[SessionUsage]) -> dict[str, int]:
    totals = {field: 0 for field in TOKEN_FIELDS}
    for session in sessions:
        for field in TOKEN_FIELDS:
            totals[field] += getattr(session, field)
    return totals


def format_int(value: int) -> str:
    return f"{value:,}"


def print_table(sessions: list[SessionUsage]) -> None:
    if not sessions:
        return

    rows = [
        (
            session.started_at[:10] or "-",
            session.session_id[:8],
            format_int(session.input_tokens),
            format_int(session.cached_input_tokens),
            format_int(session.output_tokens),
            format_int(session.total_tokens),
        )
        for session in sessions
    ]
    headers = ("Date", "Session", "Input", "Cached", "Output", "Total")
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    print("\nPer-session usage")
    print("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  ".join(
                value.ljust(widths[i]) if i < 2 else value.rjust(widths[i])
                for i, value in enumerate(row)
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sum the final cumulative token counter from each Codex session whose cwd "
            "is the project directory or one of its descendants."
        )
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=find_project_root(Path.cwd()),
        help="project root (default: nearest Git root)",
    )
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=default_sessions_dir(),
        help="Codex sessions directory (default: CODEX_HOME/sessions)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--summary-only", action="store_true", help="omit the per-session table"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project = args.project.expanduser().resolve()
    sessions_dir = args.sessions_dir.expanduser().resolve()

    if not sessions_dir.is_dir():
        print(f"error: sessions directory does not exist: {sessions_dir}", file=sys.stderr)
        return 2

    sessions, scanned_files, malformed_lines = collect_sessions(sessions_dir, project)
    totals = sum_fields(sessions)

    if args.json:
        report = {
            "project": str(project),
            "sessions_dir": str(sessions_dir),
            "scanned_files": scanned_files,
            "matched_sessions": len(sessions),
            "malformed_lines": malformed_lines,
            "totals": totals,
            "sessions": [asdict(session) for session in sessions],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(f"Project: {project}")
    print(f"Sessions: {len(sessions)} matched / {scanned_files} logs scanned")
    print(f"Total tokens:              {format_int(totals['total_tokens'])}")
    print(f"  Input tokens:            {format_int(totals['input_tokens'])}")
    print(f"    Cached input subset:   {format_int(totals['cached_input_tokens'])}")
    print(f"    Cache-write subset:    {format_int(totals['cache_write_input_tokens'])}")
    print(f"  Output tokens:           {format_int(totals['output_tokens'])}")
    print(f"    Reasoning subset:      {format_int(totals['reasoning_output_tokens'])}")
    if malformed_lines:
        print(f"Warning: skipped {malformed_lines} malformed JSONL lines")
    if not args.summary_only:
        print_table(sessions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
