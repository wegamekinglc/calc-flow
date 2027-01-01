"""Complete Markdown tables and explicitly scoped regression decisions."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass

from benchmarks import report_operator_cases as report_operators
from scripts.benchmark_suite.catalog import (
    CAPABILITIES,
    CONNECTOR_FAMILY,
    CROSS_SECTION_FAMILY,
    INTERVAL_MAX_ROWS,
    INTERVAL_SCOPE,
    REPORT_CASES,
    STREAM_ASOF_MAX_ROWS,
    STREAM_JOIN_MAX_ROWS,
    STREAM_SCOPE,
    STREAM_WINDOW_MAX_ROWS,
    worker_thread_count,
)
from scripts.benchmark_suite.cross_section import (
    MAX_RSS_GROWTH_BYTES,
    validate_cross_section_sample,
    validate_matching_cross_section_outputs,
)
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import linear_percentile

THRESHOLD_PERCENT = 5.0
ROUNDS = 2
SAMPLES = 10


def validate_shards(expected: list[str], received: list[str]) -> None:
    if Counter(expected) != Counter(received):
        missing = sorted((Counter(expected) - Counter(received)).elements())
        extra = sorted((Counter(received) - Counter(expected)).elements())
        raise ValueError(
            f"benchmark shards missing={missing}, duplicate/unexpected={extra}"
        )


def checked_samples(rounds: list[list[float]], *, minimum: int = 1) -> list[float]:
    if len(rounds) != ROUNDS or any(len(values) < minimum for values in rounds):
        raise ValueError(
            f"expected two complete rounds with at least {minimum} samples"
        )
    samples = [value for values in rounds for value in values]
    _validate_observations(samples)
    return samples


def _validate_observations(samples: list[float]) -> None:
    if any(type(value) not in (int, float) for value in samples):
        raise ValueError("benchmark samples must be numeric")
    if any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("benchmark samples must be finite and positive")


def _paired_verdict(intervals: list[dict]) -> str:
    # Protect the exact +5% endpoint from ratio/subtraction roundoff.
    threshold = THRESHOLD_PERCENT + 1e-12
    if all(interval["low"] > threshold for interval in intervals):
        return "regression"
    if any(interval["high"] > threshold for interval in intervals):
        return "inconclusive"
    if all(interval["high"] < -threshold for interval in intervals):
        return "improved"
    return "no-confirmed-regression"


def _head_statistics(case: dict, head: list[float]) -> dict:
    median = statistics.median(head)
    return {
        "head_p50": median,
        "head_p95": linear_percentile(head, 0.95),
        "head_min": min(head),
        "head_max": max(head),
        "rows_per_second": case["rows"] / median if case.get("rows") else None,
        "samples": len(head),
        "base_p50": None,
        "change_percent": None,
        "round_changes": [],
        "round_min_changes": [],
        "round_intervals": [],
    }


def comparison(case: dict, *, minimum_samples: int | None = None) -> dict:
    if case.get("correctness") is not True:
        raise ValueError(f"{case['id']}: correctness was not established")
    result = _time_statistics(case, minimum_samples)
    if case.get("family") == CROSS_SECTION_FAMILY:
        result["rss"] = _cross_section_rss(case)
    return result


def _time_statistics(case: dict, minimum_samples: int | None) -> dict:
    kind = case["comparison"]
    if minimum_samples is not None:
        minimum = minimum_samples
    else:
        minimum = SAMPLES if kind == "interleaved" else 1
    head = checked_samples(case["candidate"], minimum=minimum)
    result = _head_statistics(case, head)
    if not case["baseline"]:
        labels = {"external": "external-reference", "new": "new-coverage"}
        if kind not in labels:
            raise ValueError("missing baseline is not an implicit performance pass")
        return _checked_statistics({**result, "verdict": labels[kind]})
    if kind not in ("interleaved", "suite-blocks"):
        raise ValueError("unexpected historical comparison kind")
    return _historical_statistics(case, result, minimum)


def _rss_samples(case: dict, side: str) -> list[list[dict]]:
    rounds = [report["samples"][side] for report in case["evidence"]]
    if list(map(len, rounds)) != list(map(len, case[side])):
        raise ValueError("RSS evidence does not match the paired timing rounds")
    for samples in rounds:
        for sample in samples:
            validate_cross_section_sample(case, sample)
    return rounds


def _rss_peaks(rounds: list[list[dict]]) -> list[list[int]]:
    return [[sample["rss_peak_bytes"] for sample in samples] for samples in rounds]


def _cross_section_rss(case: dict) -> dict:
    if case["comparison"] != "interleaved":
        raise ValueError("cross-section order requires interleaved measurements")
    base, head = (_rss_samples(case, side) for side in ("baseline", "candidate"))
    validate_matching_cross_section_outputs(base, head)
    base_peaks, head_peaks = _rss_peaks(base), _rss_peaks(head)
    intervals = [
        paired_round(left, right)
        for left, right in zip(base_peaks, head_peaks, strict=True)
    ]
    return {
        "base_peak_p50_bytes": statistics.median(sum(base_peaks, [])),
        "head_peak_p50_bytes": statistics.median(sum(head_peaks, [])),
        "max_head_growth_bytes": max(
            sample["rss_peak_bytes"] - sample["rss_before_bytes"]
            for samples in head
            for sample in samples
        ),
        "round_intervals": intervals,
        "verdict": _paired_verdict(intervals),
    }


def _historical_statistics(case: dict, result: dict, minimum: int) -> dict:
    kind = case["comparison"]
    base = checked_samples(case["baseline"], minimum=minimum)
    if kind == "interleaved" and [len(r) for r in case["baseline"]] != [
        len(r) for r in case["candidate"]
    ]:
        raise ValueError("paired sample counts differ")
    changes = [
        100 * (min(right) / min(left) - 1)
        for left, right in zip(case["baseline"], case["candidate"], strict=True)
    ]
    return _checked_statistics(
        {
            **result,
            "base_p50": statistics.median(base),
            "change_percent": 100 * (result["head_p50"] / statistics.median(base) - 1),
            "round_min_changes": changes,
            **_round_statistics(case, changes),
        }
    )


def _round_statistics(case: dict, minima: list[float]) -> dict:
    if case["comparison"] == "suite-blocks":
        slow = all(change > THRESHOLD_PERCENT + 1e-12 for change in minima)
        return {
            "round_changes": minima,
            "round_intervals": [],
            "verdict": "informational-slowdown" if slow else "informational",
        }
    intervals = [
        paired_round(left, right)
        for left, right in zip(case["baseline"], case["candidate"], strict=True)
    ]
    return {
        "round_changes": [interval["median"] for interval in intervals],
        "round_intervals": intervals,
        "verdict": _paired_verdict(intervals),
    }


def _checked_statistics(result: dict) -> dict:
    values = [value for value in result.values() if type(value) in (int, float)]
    values.extend(result["round_changes"])
    values.extend(result["round_min_changes"])
    values.extend(
        value for item in result["round_intervals"] for value in item.values()
    )
    if any(not math.isfinite(value) for value in values):
        raise ValueError("derived benchmark statistics are nonfinite")
    return result


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def table(headers: list[str], rows: list[list[object]]) -> str:
    cells = [[_cell(value) for value in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in cells
    ]
    lines.insert(1, "|" + "|".join("-" * (width + 2) for width in widths) + "|")
    return "\n".join(lines)


def _milliseconds(value: float | None) -> str:
    return "—" if value is None else f"{value * 1000:.6f}"


def _peak_rss_samples(samples: object) -> list[int]:
    if not isinstance(samples, list):
        return []
    peaks = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        peak = sample.get("process_peak_rss_bytes")
        if type(peak) is int and peak > 0:
            peaks.append(peak)
    return peaks


def _process_peak_rss_medians(case: dict) -> dict[str, float | None]:
    evidence = case.get("evidence")
    if not isinstance(evidence, list):
        return {"baseline": None, "candidate": None}
    values: dict[str, list[int]] = {"baseline": [], "candidate": []}
    for round_ in evidence:
        samples = round_.get("samples") if isinstance(round_, dict) else None
        if not isinstance(samples, dict):
            continue
        for side in values:
            values[side].extend(_peak_rss_samples(samples.get(side)))
    return {
        side: statistics.median(samples) if samples else None
        for side, samples in values.items()
    }


def _process_rss_change(round_: object, count: int) -> float | None:
    samples = round_.get("samples") if isinstance(round_, dict) else None
    if not isinstance(samples, dict):
        return None
    medians = []
    for side in ("baseline", "candidate"):
        raw = samples.get(side)
        peaks = _peak_rss_samples(raw)
        if len(peaks) != count or len(raw) != count:
            return None
        medians.append(statistics.median(peaks))
    return 100 * (medians[1] / medians[0] - 1)


def _process_rss_trend(case: dict) -> str:
    if case["comparison"] != "interleaved":
        return "unpaired"
    evidence = case.get("evidence")
    if not isinstance(evidence, list) or len(evidence) != ROUNDS:
        return "incomplete RSS"
    changes = []
    for round_, times in zip(evidence, case["candidate"], strict=True):
        change = _process_rss_change(round_, len(times))
        if change is None:
            return "incomplete RSS"
        changes.append(change)
    return _process_rss_label(changes)


def _process_rss_label(changes: list[float]) -> str:
    growth = [change > THRESHOLD_PERCENT + 1e-12 for change in changes]
    if all(growth):
        label = "repeated growth"
    elif any(growth):
        label = "mixed"
    else:
        label = "within threshold"
    return label + " (" + ", ".join(f"{value:+.2f}%" for value in changes) + ")"


def _rss_mib(value: float | None) -> str:
    return "—" if value is None else f"{value / 2**20:.2f}"


def _result_row(case: dict, result: dict | None) -> list[object]:
    dimensions = f"N={case.get('rows', '—')}"
    if "history_rows" in case:
        dimensions += f", H0={case['history_rows']}"
    if "batch_rows" in case:
        dimensions += f", B={case['batch_rows']:,}"
    scope = case["scope"]
    if "dependency_migration" in case.get("metadata", {}):
        scope += " (cross-dependency release)"
    if case.get("execution") == "sql":
        scope += " (SQL-backed)"
    elif case.get("execution") == "symbolic-modulo-or-sql":
        scope += " (symbolic modulo or SQL fallback)"
    prefix = [case["id"], dimensions, scope]
    rss = _process_peak_rss_medians(case)
    rss_cells = [_rss_mib(rss["baseline"]), _rss_mib(rss["candidate"])]
    if result is None:
        return [
            *prefix,
            *(["—"] * 5),
            *rss_cells,
            *(["—"] * 3),
            "error",
        ]
    changes = (
        ", ".join(f"{value:+.2f}%" for value in result["round_min_changes"]) or "—"
    )
    change = result["change_percent"]
    throughput = result["rows_per_second"]
    return [
        *prefix,
        _milliseconds(result["base_p50"]),
        _milliseconds(result["head_p50"]),
        _milliseconds(result["head_p95"]),
        f"{throughput:,.0f}" if throughput is not None else "—",
        f"{change:+.2f}%" if change is not None else "—",
        *rss_cells,
        _process_rss_trend(case),
        changes,
        _paired_cell(result["round_intervals"]),
        result["verdict"],
    ]


def _paired_cell(intervals: list[dict]) -> str:
    return (
        "; ".join(
            f"{item['median']:+.2f}% [{item['low']:+.2f}%, {item['high']:+.2f}%]"
            for item in intervals
        )
        or "—"
    )


@dataclass(frozen=True)
class BenchmarkReport:
    markdown: str
    evidence_errors: list[str]
    regressions: list[str]
    resource_errors: list[str]

    @property
    def errors(self) -> list[str]:
        """Keep the complete list of blocking reasons for summary.json consumers."""
        return [
            *self.evidence_errors,
            *self.resource_errors,
            *(f"{name}: repeated regression exceeds +5%" for name in self.regressions),
        ]


def render_report(
    cases: list[dict],
    errors: list[str],
    baseline: str | None = None,
    rust_baseline: str | None = None,
) -> str:
    return build_report(cases, errors, baseline, rust_baseline).markdown


def build_report(
    cases: list[dict],
    errors: list[str],
    baseline: str | None = None,
    rust_baseline: str | None = None,
) -> BenchmarkReport:
    rows = []
    metrics = []
    statistics_by_case = {}
    failures = list(errors)
    for case in sorted(cases, key=lambda item: item["id"]):
        target = metrics if case.get("kind") == "metric" else rows
        formatted, problem, statistics = _format_case(case)
        target.append(formatted)
        if statistics is not None:
            statistics_by_case[case["id"]] = statistics
        if problem is not None:
            failures.append(problem)
    failures = list(dict.fromkeys(failures))
    regressions, rss = _performance_findings(statistics_by_case)
    resource_errors = _rss_budget_errors(rss)
    parts = [
        *_result_tables(cases, rows, metrics, baseline, rust_baseline),
        *_variant_sections(cases),
        *_report_operator_section(cases),
        *_connector_section(cases),
        *_cross_section_rss_section(rss),
        *_finding_section("Confirmed performance regressions", regressions),
        *_finding_section("Resource budget exceeded", resource_errors),
        *_finding_section("Incomplete or invalid evidence", failures),
    ]
    return BenchmarkReport(
        "\n".join(parts) + "\n", failures, regressions, resource_errors
    )


def _performance_findings(statistics_by_case: dict) -> tuple[list[str], dict]:
    rss = {
        name: result["rss"]
        for name, result in statistics_by_case.items()
        if "rss" in result
    }
    regressions = [
        name
        for name, result in statistics_by_case.items()
        if result["verdict"] == "regression"
    ]
    regressions.extend(
        f"{name} (peak RSS)"
        for name, result in rss.items()
        if result["verdict"] == "regression"
    )
    return regressions, rss


def _rss_budget_errors(rss: dict) -> list[str]:
    return [
        f"{name}: execution RSS growth "
        f"{result['max_head_growth_bytes'] / 2**20:.2f} MiB "
        f"exceeds {MAX_RSS_GROWTH_BYTES // 2**20} MiB"
        for name, result in rss.items()
        if result["max_head_growth_bytes"] > MAX_RSS_GROWTH_BYTES
    ]


def _cross_section_rss_section(rss: dict) -> list[str]:
    if not rss:
        return []
    rows = [
        [
            name,
            f"{result['base_peak_p50_bytes'] / 2**20:.2f}",
            f"{result['head_peak_p50_bytes'] / 2**20:.2f}",
            f"{result['max_head_growth_bytes'] / 2**20:.2f}",
            _paired_cell(result["round_intervals"]),
            result["verdict"],
        ]
        for name, result in rss.items()
    ]
    return [
        "",
        "## Cross-section peak RSS",
        "",
        "Peak RSS is measured from prepared Arrow input through full Arrow output. "
        "Paired peaks use the same +5% rule as latency. Each candidate sample "
        f"has a {MAX_RSS_GROWTH_BYTES // 2**20} MiB execution RSS growth limit.",
        "",
        table(
            [
                "Case",
                "Base P50 MiB",
                "Head P50 MiB",
                "Max head growth MiB",
                "Paired median [CI]",
                "Result",
            ],
            rows,
        ),
    ]


def _finding_section(title: str, items: list[str]) -> list[str]:
    if not items:
        return []
    return ["", f"## {title}", "", *(f"- {_cell(item)}" for item in items)]


def _result_tables(
    cases: list[dict],
    rows: list,
    metrics: list,
    baseline: str | None,
    rust_baseline: str | None,
) -> list[str]:
    header = [
        "Case",
        "Dimensions",
        "Timed scope",
        "Base P50 ms",
        "Head P50 ms",
        "P95 ms",
        "Rows/s",
        "Change",
        "Base peak RSS MiB",
        "Head peak RSS MiB",
        "Process peak RSS trend",
        "Round min changes",
        "Paired median [CI]",
        "Result",
    ]
    annotations = []
    if baseline:
        annotations.extend([f"Baseline: {baseline}", ""])
    if rust_baseline:
        annotations.extend(
            [f"Rust and cross-section order baseline: {rust_baseline}", ""]
        )
    parts = [
        "# Complete benchmark results",
        "",
        *annotations,
        f"{len(rows) + len(metrics)} result rows; positive changes mean "
        "longer runtimes for timing and higher RSS for memory. "
        "No top-N filtering.",
        "",
        "Historical engine/warm gates use two rounds of ten interleaved samples; "
        "both paired-median confidence lower bounds must exceed +5% to fail. "
        "The conservative exact 95% order-statistic interval has 97.85% coverage "
        "at ten pairs under the iid assumption. Intervals crossing +5% are "
        "inconclusive, not proof of equivalence. Round minima remain diagnostic.",
        "Existing suite-block comparisons and cross-library references "
        "are informational. Peak RSS columns report each worker process's "
        "lifetime high-water mark. For complete interleaved cases, the trend "
        "shows each round's change in median process peak RSS. Repeated growth "
        f"exceeds +{THRESHOLD_PERCENT:g}% in both rounds. This diagnostic does "
        "not affect timing verdicts or execution RSS gates.",
        "",
        table(header, rows),
    ]
    if metrics:
        parts.extend(
            [
                "",
                "## Allocation metrics",
                "",
                table(["Case", "Metric", "Base", "Head", "Delta", "Result"], metrics),
            ]
        )
    cross_library = _cross_library_table(cases)
    if cross_library:
        parts.extend(
            [
                "",
                "## Cross-library comparison",
                "",
                "Head P50 milliseconds, same input and materialized Arrow output. "
                "Native streaming starts with empty rolling state on a ready runner "
                "and excludes runner startup and shutdown; enqueue, tasks/channels, "
                "rolling, watermarks and Arrow materialization remain timed. "
                "Calc Flow SQL executes a compiled plan whose per-plan query-template "
                "cache is warmed before sampling; raw DataFusion creates a fresh "
                "`SessionContext` and plans each sample. Effective Calc Flow "
                "partitions can be lower than the requested 4T. The Calc Flow stream "
                "`filter` case uses symbolic modulo when the wheel supports it "
                "and an equivalent SQL predicate otherwise. Finance-Python engine "
                "samples include frame copy/masking with GC disabled; the "
                "report-operator Finance table times only `transform`. See "
                "docs/benchmark-suite.md for pinned versions, batch sizes, and "
                "exact scopes. Other columns "
                "use their declared execute-to-Arrow boundaries. This is not a "
                "kernel-only ranking. Ten-row SMA cases have no full-window outputs.",
                "",
                cross_library,
            ]
        )
    return parts


def _report_operator_section(cases: list[dict]) -> list[str]:
    cells = {
        (case["scenario"], case["backend"]): case
        for case in cases
        if case.get("family") == report_operators.SHARD_FAMILY
    }
    if not cells:
        return []

    def cell(operator: str, backend: str) -> str:
        if (
            backend == report_operators.FINANCE_BACKEND
            and operator in report_operators.NO_FINANCE_EQUIVALENT
        ):
            return "unsupported"
        result = cells.get((operator, backend))
        return _head_p50_cell(result) if result else "missing"

    return [
        "",
        "## Report operator comparison",
        "",
        "Head P50 milliseconds on 64,000 rows and 64 entities. Native Batch "
        "executes compiled expressions. Streaming measures a ready runner over "
        "ten complete timestamp chunks. Finance-Python measures the public "
        "transform over the prepared frame and leaves GC enabled. The engine "
        "matrix's Finance-Python cases additionally copy the prepared frame, mask "
        "the first window, and disable GC, so the two Finance-Python scopes are "
        "not directly comparable.",
        "",
        table(
            ["Operator", "Native Batch", "Native Streaming", "Finance-Python"],
            [
                [
                    operator,
                    *(
                        cell(operator, backend)
                        for backend in report_operators.BACKEND_SCOPES
                    ),
                ]
                for operator in report_operators.OPERATORS
            ],
        ),
        "",
        *(
            f"- `{name}`: {reason}."
            for name, reason in report_operators.NO_FINANCE_EQUIVALENT.items()
        ),
    ]


def _variant_sections(cases: list[dict]) -> list[str]:
    parts = []
    for variant, title in (
        ("small-batch", "Small-batch native variants"),
        ("checkpoint-recovery", "Checkpoint lifecycle variants"),
    ):
        selected = [case for case in cases if case.get("variant") == variant]
        if selected:
            rows = [
                [
                    case["rows"],
                    case["scenario"],
                    case["backend"],
                    worker_thread_count(case),
                    case["batch_rows"],
                    _head_p50_cell(case),
                    case["scope"],
                ]
                for case in selected
            ]
            parts.extend(
                [
                    "",
                    f"## {title}",
                    "",
                    (
                        "Checkpoint lifecycle timing includes its declared 100 ms "
                        "delay, durable epoch acknowledgement, cancellation, "
                        "manifest recovery and runner restart. "
                        "It is separate from throughput timing."
                    )
                    if variant == "checkpoint-recovery"
                    else (
                        "Ready native execution with 1,024-row batches "
                        "and exact-cursor sources."
                    ),
                    "",
                    table(
                        [
                            "Rows",
                            "Scenario",
                            "Backend",
                            "Tokio workers",
                            "Batch rows",
                            "Head P50 ms",
                            "Scope",
                        ],
                        rows,
                    ),
                ]
            )
    return parts


def _format_case(case: dict) -> tuple[list[object], str | None, dict | None]:
    metric = case.get("kind") == "metric"
    if case.get("family") == CONNECTOR_FAMILY and case["status"] in (
        "blocked",
        "unsupported",
    ):
        row = _result_row(case, None)
        row[-1] = case["status"]
        problem = (
            f"{case['id']}: {case['reason']}" if case.get("deployment_gap") else None
        )
        return row, problem, None
    if case["status"] == "ok":
        try:
            if metric:
                return _metric_row(case), None, None
            result = comparison(case)
            return _result_row(case, result), None, result
        except (KeyError, TypeError, ValueError) as error:
            problem = str(error)
    else:
        problem = case.get("error", "failed")
    invalid = {**case, "status": "error"}
    row = _metric_row(invalid) if metric else _result_row(invalid, None)
    return row, f"{case['id']}: {problem}", None


def _connector_section(cases: list[dict]) -> list[str]:
    connectors = [case for case in cases if case.get("family") == CONNECTOR_FAMILY]
    if not connectors:
        return []
    rows = []
    for case in connectors:
        detail = case.get("reason", case.get("error", ""))
        raw = [sample["result"] for sample in case.get("connector_samples", ())]
        rows.append(
            [
                case["id"],
                case["status"],
                case.get("encoding", "—"),
                case.get("durability", "—"),
                _connector_metric(raw, "first_visible_seconds"),
                _connector_metric(raw, "engine_peak_rss_bytes", 2**20),
                detail,
            ]
        )
    return [
        "",
        "## Connector comparisons",
        "",
        "Same fixture and CPU budget within each scenario, with two independent "
        "drains per measured engine. The timing table reports medians; "
        "these connector rows are informational coverage and peer references. "
        "CPU samples and exact timing boundaries are retained with the raw artifacts.",
        "",
        table(
            [
                "Case",
                "Status",
                "Encoding",
                "Durability",
                "First ID (s)",
                "Peak engine RSS (MiB)",
                "Detail",
            ],
            rows,
        ),
    ]


def _connector_metric(samples: list[dict], key: str, scale: int = 1) -> str:
    values = [sample[key] for sample in samples if sample.get(key) is not None]
    return f"{statistics.median(values) / scale:.3f}" if values else "—"


def _metric_row(case: dict) -> list[object]:
    if case["status"] != "ok":
        return [case["id"], case.get("metric", "unknown"), "—", "—", "—", "error"]
    base, head = case["baseline_value"], case["candidate_value"]
    validate_metric(case)
    return [
        case["id"],
        case["metric"],
        f"{base:g}",
        f"{head:g}",
        f"{head - base:+g}",
        "informational",
    ]


def validate_metric(case: dict) -> None:
    if case.get("correctness") is not True:
        raise ValueError("allocation correctness was not established")
    for value in (case["baseline_value"], case["candidate_value"]):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid allocation metric")


def _head_p50_cell(case: dict) -> str:
    if case["status"] != "ok":
        return "error"
    try:
        return _milliseconds(comparison(case)["head_p50"])
    except (KeyError, TypeError, ValueError):
        return "invalid"


def _reference_cell(case: dict | None) -> str:
    if case is None:
        return "missing"
    if (
        case["status"] == "ok"
        and case.get("backend", "").startswith("calc-flow-stream")
        and case.get("scope")
        != (INTERVAL_SCOPE if case.get("scenario") == "interval_join" else STREAM_SCOPE)
    ):
        return "invalid scope"
    return _head_p50_cell(case)


def _cross_library_table(cases: list[dict]) -> str:
    selected = [
        case
        for case in cases
        if case.get("family") == "engines" and not case.get("variant")
    ]
    if not selected:
        return ""
    index = {
        (case["rows"], case["scenario"], case["backend"]): case for case in selected
    }
    rows = [
        _cross_library_row(size, scenario, index)
        for size in sorted({case["rows"] for case in selected})
        for scenario in REPORT_CASES
    ]
    return table(
        [
            "Rows",
            "Scenario",
            "Native stream (ready, 1T)",
            "Native stream (ready, 4T)",
            "Calc Flow SQL (1T)",
            "Calc Flow SQL (4T)",
            "DataFusion (4T)",
            "Polars (4T)",
            "Polars (1T)",
            "TA-Lib",
            "Finance-Python",
        ],
        rows,
    )


def _cross_library_row(size: int, scenario: str, index: dict) -> list[object]:
    backends = (
        "calc-flow-stream-1t",
        "calc-flow-stream",
        "calc-flow-sql-1t",
        "calc-flow-sql",
        "datafusion",
        "polars",
        "polars-1t",
        "ta-lib",
        "finance-python",
    )

    def cell(backend: str) -> object:
        cap = {
            "join": STREAM_JOIN_MAX_ROWS,
            "asof_join": STREAM_ASOF_MAX_ROWS,
            "window_sum": STREAM_WINDOW_MAX_ROWS,
        }.get(scenario)
        if (
            scenario not in CAPABILITIES[backend]
            or scenario == "interval_join"
            and size > INTERVAL_MAX_ROWS
            or (
                backend.startswith("calc-flow-stream")
                and cap is not None
                and size > cap
            )
        ):
            return "unsupported"
        return _reference_cell(index.get((size, scenario, backend)))

    return [size, scenario, *(cell(backend) for backend in backends)]
