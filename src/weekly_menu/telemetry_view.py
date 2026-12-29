"""Local JSONL telemetry reader and Rich terminal waterfall/metrics viewer."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

# Key span attributes surfaced inline in the terminal waterfall view.
_HIGHLIGHT_ATTR_KEYS: tuple[tuple[str, str], ...] = (
    ("gen_ai.request.model", "model"),
    ("gen_ai.agent.name", "agent"),
    ("weekly_menu.recipe_key", "recipe"),
    ("weekly_menu.origin_country", "country"),
    ("weekly_menu.origin_language", "lang"),
    ("weekly_menu.cache_hit", "cache_hit"),
    ("weekly_menu.grounding_url_count", "urls"),
    ("weekly_menu.hard_issues", "hard"),
    ("weekly_menu.soft_issues", "soft"),
    ("weekly_menu.swap_count", "swaps"),
    ("gen_ai.usage.input_tokens", "in_tok"),
    ("gen_ai.usage.output_tokens", "out_tok"),
    ("error.type", "error"),
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSON Lines records from a local file, ignoring blank lines."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            records.append(decoded)
    return records


def summarize_traces(spans: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group span records by trace_id and return newest-first trace summaries."""
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        trace_id = span.get("trace_id")
        if isinstance(trace_id, str) and trace_id:
            by_trace[trace_id].append(span)

    summaries: list[dict[str, Any]] = []
    for trace_id, group in by_trace.items():
        group_sorted = sorted(
            group,
            key=lambda s: (s.get("start_time_unix_nano") or 0, s.get("span_id") or ""),
        )
        span_ids = {s.get("span_id") for s in group_sorted}
        roots = [s for s in group_sorted if s.get("parent_span_id") not in span_ids]
        root = roots[0] if roots else group_sorted[0]

        starts = [
            s["start_time_unix_nano"]
            for s in group_sorted
            if isinstance(s.get("start_time_unix_nano"), int)
        ]
        ends = [
            s["end_time_unix_nano"]
            for s in group_sorted
            if isinstance(s.get("end_time_unix_nano"), int)
        ]
        if starts and ends:
            duration_ms = round((max(ends) - min(starts)) / 1_000_000, 2)
        else:
            duration_ms = float(root.get("duration_ms") or 0.0)

        error_count = sum(
            1
            for s in group_sorted
            if (s.get("status") or {}).get("code") == "ERROR"
        )

        run_id: str | None = None
        command: str | None = None
        for s in (root, *group_sorted):
            attrs = s.get("attributes") or {}
            if run_id is None and attrs.get("weekly_menu.run_id"):
                run_id = str(attrs["weekly_menu.run_id"])
            if command is None and attrs.get("weekly_menu.command"):
                command = str(attrs["weekly_menu.command"])
            if run_id and command:
                break

        summaries.append(
            {
                "trace_id": trace_id,
                "run_id": run_id,
                "command": command,
                "root_name": str(root.get("name") or ""),
                "started_at": root.get("start_time") or "",
                "start_time_unix_nano": min(starts) if starts else 0,
                "duration_ms": duration_ms,
                "span_count": len(group_sorted),
                "error_count": error_count,
                "status": "ERROR" if error_count > 0 else "OK",
            }
        )

    summaries.sort(key=lambda item: item["start_time_unix_nano"], reverse=True)
    return summaries


def select_trace_spans(
    spans: Sequence[dict[str, Any]],
    query: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Select all spans for a trace by trace_id/run_id prefix (or latest trace if None)."""
    summaries = summarize_traces(spans)
    if not summaries:
        raise ValueError("No traces recorded yet.")

    if query is None:
        target_id = summaries[0]["trace_id"]
    else:
        needle = query.strip().lower()
        matches = [
            item["trace_id"]
            for item in summaries
            if item["trace_id"].lower().startswith(needle)
            or (item["run_id"] and str(item["run_id"]).lower().startswith(needle))
        ]
        if not matches:
            raise ValueError(f"No trace matching '{query}' found.")
        if len(matches) > 1:
            preview = ", ".join(m[:12] for m in matches[:5])
            raise ValueError(
                f"Ambiguous trace prefix '{query}' matched {len(matches)} traces: {preview}"
            )
        target_id = matches[0]

    selected = [s for s in spans if s.get("trace_id") == target_id]
    selected.sort(key=lambda s: (s.get("start_time_unix_nano") or 0, s.get("span_id") or ""))
    return target_id, selected


def _format_ms(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms >= 1000:
        return f"{ms / 1000:.2f}s"
    return f"{ms:.1f}ms"


def _format_highlights(span: dict[str, Any]) -> str:
    attrs = span.get("attributes") or {}
    parts: list[str] = []
    scope_name = (span.get("scope") or {}).get("name") or ""
    if scope_name and scope_name != "weekly_menu":
        parts.append(f"scope={scope_name}")
    for key, label in _HIGHLIGHT_ATTR_KEYS:
        if key in attrs and attrs[key] is not None:
            parts.append(f"{label}={attrs[key]}")
    return ", ".join(parts)


def render_traces_table(
    summaries: Sequence[dict[str, Any]],
    *,
    limit: int = 20,
    target_console: Console,
) -> None:
    """Render a Rich summary table of locally recorded OpenTelemetry traces."""
    table = Table(title=f"Local OpenTelemetry Traces (showing up to {limit})")
    table.add_column("Trace ID", style="cyan", no_wrap=True)
    table.add_column("Run ID", style="dim", no_wrap=True)
    table.add_column("Root Span / Command", style="bold")
    table.add_column("Started (UTC)", no_wrap=True)
    table.add_column("Duration", justify="right", no_wrap=True)
    table.add_column("Spans", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)

    for item in summaries[:limit]:
        status_text = (
            Text("ERROR", style="bold red")
            if item["status"] == "ERROR"
            else Text("OK", style="green")
        )
        started = str(item["started_at"] or "")[:19].replace("T", " ")
        label = item["root_name"]
        if item["command"] and item["command"] not in label:
            label = f"{label} ({item['command']})"
        table.add_row(
            item["trace_id"][:12],
            str(item["run_id"] or "-"),
            escape(label),
            started,
            _format_ms(item["duration_ms"]),
            str(item["span_count"]),
            status_text,
        )

    target_console.print(table)


def _render_waterfall_bar(
    start_ns: int | None,
    end_ns: int | None,
    trace_start_ns: int,
    trace_span_ns: int,
    width: int = 12,
) -> str:
    if start_ns is None or end_ns is None or trace_span_ns <= 0:
        return "░" * width
    rel_start = max(0.0, min(1.0, (start_ns - trace_start_ns) / trace_span_ns))
    rel_end = max(rel_start, min(1.0, (end_ns - trace_start_ns) / trace_span_ns))
    start_col = int(rel_start * width)
    end_col = max(start_col + 1, int(round(rel_end * width)))
    end_col = min(width, end_col)
    if start_col >= width:
        start_col = width - 1
        end_col = width
    return ("░" * start_col) + ("█" * (end_col - start_col)) + ("░" * (width - end_col))


def render_trace_waterfall(
    trace_id: str,
    spans: Sequence[dict[str, Any]],
    *,
    target_console: Console,
) -> None:
    """Render an indented parent-child span waterfall directly in the terminal."""
    ordered = sorted(
        spans,
        key=lambda s: (s.get("start_time_unix_nano") or 0, s.get("span_id") or ""),
    )
    by_id = {s.get("span_id"): s for s in ordered}
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for span in ordered:
        parent_id = span.get("parent_span_id")
        key = parent_id if parent_id in by_id else None
        children[key].append(span)

    starts = [
        s["start_time_unix_nano"]
        for s in ordered
        if isinstance(s.get("start_time_unix_nano"), int)
    ]
    ends = [
        s["end_time_unix_nano"]
        for s in ordered
        if isinstance(s.get("end_time_unix_nano"), int)
    ]
    trace_start = min(starts) if starts else 0
    trace_end = max(ends) if ends else trace_start
    total_ns = max(1, trace_end - trace_start)
    total_ms = round((trace_end - trace_start) / 1_000_000, 2) if starts and ends else 0.0

    target_console.print(
        f"[bold]Trace[/bold] [cyan]{trace_id}[/cyan]  "
        f"[dim]({len(ordered)} spans, total {_format_ms(total_ms)})[/dim]"
    )

    table = Table(show_header=True, box=None, pad_edge=False)
    table.add_column("Span Hierarchy", min_width=36, ratio=3, overflow="fold")
    table.add_column("Timeline", no_wrap=True, style="blue")
    table.add_column("Duration", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details", style="dim", ratio=2, overflow="fold")

    visited: set[str] = set()

    def _walk(node: dict[str, Any], prefix: str, is_last: bool, is_root: bool) -> None:
        span_id = str(node.get("span_id") or "")
        if span_id in visited:
            return
        visited.add(span_id)

        branch = "" if is_root else ("└─ " if is_last else "├─ ")
        name = escape(str(node.get("name") or ""))
        bar = _render_waterfall_bar(
            node.get("start_time_unix_nano"),
            node.get("end_time_unix_nano"),
            trace_start,
            total_ns,
        )
        status_code = (node.get("status") or {}).get("code") or "UNSET"
        status_text = (
            Text("ERR", style="bold red")
            if status_code == "ERROR"
            else Text("OK", style="green")
        )
        details = escape(_format_highlights(node))
        table.add_row(
            f"{prefix}{branch}{name}",
            bar,
            _format_ms(node.get("duration_ms")),
            status_text,
            details,
        )

        # Surface recorded exception details on error spans.
        for event in node.get("events") or []:
            if event.get("name") == "exception":
                ev_attrs = event.get("attributes") or {}
                exc_type = ev_attrs.get("exception.type", "Exception")
                exc_msg = ev_attrs.get("exception.message", "")
                next_prefix = prefix + ("" if is_root else ("  " if is_last else "│ "))
                table.add_row(
                    f"{next_prefix}  [red]! {escape(str(exc_type))}[/red]",
                    "",
                    "",
                    Text("EXC", style="red"),
                    escape(str(exc_msg)),
                )

        kids = children.get(span_id, [])
        child_prefix = prefix + ("" if is_root else ("  " if is_last else "│ "))
        for idx, kid in enumerate(kids):
            _walk(kid, child_prefix, idx == len(kids) - 1, is_root=False)

    roots = children.get(None, [])
    for idx, root in enumerate(roots):
        _walk(root, "", idx == len(roots) - 1, is_root=True)

    target_console.print(table)


def aggregate_metrics(
    snapshots: Sequence[dict[str, Any]],
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Aggregate metric datapoints across the latest local JSONL metric snapshots."""
    selected = list(snapshots[-limit:]) if (limit is not None and limit > 0) else list(snapshots)

    grouped: dict[tuple[str, str, str, str, tuple[tuple[str, str], ...]], dict[str, Any]] = {}
    for snapshot in selected:
        for scope in snapshot.get("scopes") or []:
            scope_name = str(scope.get("name") or "")
            for metric in scope.get("metrics") or []:
                m_name = str(metric.get("name") or "")
                m_type = str(metric.get("type") or "")
                m_unit = str(metric.get("unit") or "")
                for dp in metric.get("data_points") or []:
                    attrs = dp.get("attributes") or {}
                    attr_key = tuple(sorted((str(k), str(v)) for k, v in attrs.items()))
                    key = (scope_name, m_name, m_type, m_unit, attr_key)
                    if key not in grouped:
                        grouped[key] = {
                            "scope": scope_name,
                            "name": m_name,
                            "type": m_type,
                            "unit": m_unit,
                            "attributes": dict(attrs),
                            "value": 0.0,
                            "count": 0,
                            "sum": 0.0,
                            "min": None,
                            "max": None,
                        }
                    entry = grouped[key]
                    if m_type == "histogram":
                        pt_count = int(dp.get("count") or 0)
                        pt_sum = float(dp.get("sum") or 0.0)
                        pt_min = dp.get("min")
                        pt_max = dp.get("max")
                        entry["count"] += pt_count
                        entry["sum"] += pt_sum
                        if pt_min is not None:
                            entry["min"] = (
                                pt_min if entry["min"] is None else min(entry["min"], pt_min)
                            )
                        if pt_max is not None:
                            entry["max"] = (
                                pt_max if entry["max"] is None else max(entry["max"], pt_max)
                            )
                    elif m_type == "gauge":
                        entry["value"] = float(dp.get("value") or 0.0)
                        entry["count"] += 1
                    else:
                        entry["value"] += float(dp.get("value") or 0.0)
                        entry["count"] += 1

    rows = list(grouped.values())
    for row in rows:
        if row["type"] == "histogram":
            row["avg"] = round(row["sum"] / row["count"], 2) if row["count"] else 0.0
            row["sum"] = round(row["sum"], 2)
            if row["min"] is not None:
                row["min"] = round(float(row["min"]), 2)
            if row["max"] is not None:
                row["max"] = round(float(row["max"]), 2)
        else:
            if float(row["value"]).is_integer():
                row["value"] = int(row["value"])
            else:
                row["value"] = round(float(row["value"]), 2)

    rows.sort(key=lambda r: (r["scope"], r["name"], sorted(r["attributes"].items())))
    return rows


def render_metrics_table(
    rows: Sequence[dict[str, Any]],
    *,
    snapshot_count: int,
    target_console: Console,
) -> None:
    """Render aggregated local OpenTelemetry metrics in a Rich table."""
    table = Table(title=f"Local OpenTelemetry Metrics ({snapshot_count} snapshot(s))")
    table.add_column("Metric", style="bold cyan", min_width=24, overflow="fold")
    table.add_column("Type", style="dim", no_wrap=True)
    table.add_column("Attributes", overflow="fold")
    table.add_column("Summary", justify="right", no_wrap=True)

    for row in rows:
        name = row["name"]
        if row["scope"] and row["scope"] != "weekly_menu":
            name = f"[{row['scope']}] {name}"
        attrs_str = ", ".join(f"{k}={v}" for k, v in sorted(row["attributes"].items()))
        unit = f" {row['unit']}" if row["unit"] and not row["unit"].startswith("{") else ""
        if row["type"] == "histogram":
            summary = (
                f"n={row['count']} avg={row['avg']}{unit} "
                f"min={row['min']} max={row['max']}"
            )
        else:
            summary = f"{row['value']}{unit}"
        table.add_row(
            escape(name),
            row["type"],
            escape(attrs_str or "-"),
            escape(summary),
        )

    target_console.print(table)
