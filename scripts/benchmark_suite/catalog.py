"""Single source of truth for CI dimensions and supported comparisons."""

from __future__ import annotations

import ast
from pathlib import Path

from benchmarks import report_operator_cases as report_operators
from scripts.benchmark_suite.connector_catalog import CONNECTOR_FAMILY, connector_cases

ROW_SCALES = tuple(10**power for power in range(1, 8))
LEGACY_SCALES = ("overhead", "small", "standard", "nightly")
CROSS_SECTION_FAMILY = "cross-section-order"
CROSS_SECTION_ROWS = 1_280_000
FIRST_PARENT_FAMILIES = frozenset(("rust", CROSS_SECTION_FAMILY))
CATALOG_FAMILIES = frozenset(
    (
        "engines",
        "warm",
        report_operators.SHARD_FAMILY,
        CROSS_SECTION_FAMILY,
        CONNECTOR_FAMILY,
    )
)
SQL_CASES = (
    "projection",
    "filter",
    "group_by",
    "join",
    "interval_join",
    "sma20",
    "dual_sma",
    "average",
    "argmax64",
    "argmax256",
    "unique64",
    "cs_mean",
    "window_sum",
    "asof_join",
)
POLARS_CASES = (
    "projection",
    "filter",
    "group_by",
    "join",
    "interval_join",
    "sma20",
    "dual_sma",
    "average",
    "argmax64",
    "argmax256",
    "unique64",
    "cs_mean",
    "window_sum",
    "asof_join",
)
POLARS_SINGLE_THREAD_CASES = POLARS_CASES[:]
POLARS_ENGINE = "streaming"
ROLLING_CASES = ("sma20", "dual_sma")
# Keep this declarative so baseline readers can resolve it without running code.
STREAM_CASES = (
    "projection",
    "filter",
    "group_by",
    "join",
    "interval_join",
    "sma20",
    "dual_sma",
    "average",
    "argmax64",
    "argmax256",
    "unique64",
    "cs_mean",
    "window_sum",
    "asof_join",
)
FINANCE_CASES = (
    "sma20",
    "dual_sma",
    "average",
    "argmax64",
    "argmax256",
    "unique64",
    "cs_mean",
)
REPORT_CASES = SQL_CASES + tuple(
    scenario for scenario in STREAM_CASES if scenario not in SQL_CASES
)
CAPABILITIES = {
    "calc-flow-sql-1t": SQL_CASES,
    "calc-flow-sql": SQL_CASES,
    "datafusion": SQL_CASES,
    "polars": POLARS_CASES,
    "polars-1t": POLARS_SINGLE_THREAD_CASES,
    "calc-flow-stream-1t": STREAM_CASES,
    "calc-flow-stream": STREAM_CASES,
    "ta-lib": ROLLING_CASES,
    "finance-python": FINANCE_CASES,
}
STREAM_JOIN_MAX_ROWS = None
STREAM_ASOF_MAX_ROWS = None
STREAM_WINDOW_MAX_ROWS = None
THREADS = 4
CALC_FLOW_THREADS = 4
DATAFUSION_THREADS = 4
POLARS_THREADS = 4
BATCH_ROWS = 1_000_000
CONTRACT = "calc-flow-benchmark-suite-v3"
STREAM_SCOPE = "ready-enqueue-to-arrow/bounded-feeds-v7"
FINANCE_SCOPE = "pandas-transform-to-numpy"
INTERVAL_MAX_ROWS = 1_000_000
INTERVAL_SCOPE = "ready-enqueue-to-arrow/retained-interval-v2"
SMALL_BATCH_ROWS = 1024
SMALL_BATCH_SCENARIOS = ("projection", "join", "interval_join", "asof_join")
SMALL_BATCH_SCOPE = "ready-enqueue-to-arrow/exact-cursor-batch-1024-v1"
CHECKPOINT_ROW_SCALES = ("100000", "1000000")
CHECKPOINT_SCOPE = "ready-enqueue-checkpoint-100ms-ack-recover-to-arrow-v1"
STREAM_EVIDENCE_FIELDS = (
    "batch_rows",
    "checkpoint_interval_millis",
    "replay_mode",
    "workload",
    "scope",
    "source_mode",
    "source_bindings",
)


def stream_dimensions(scenario: str, batch_rows: int, checkpoint: bool) -> dict:
    """Describe a ready throughput or checkpoint/recovery lifecycle case."""

    return {
        "batch_rows": batch_rows,
        "checkpoint_interval_millis": 100 if checkpoint else None,
        "replay_mode": "exact-cursor",
        "workload": "checkpoint-duration" if checkpoint else "throughput",
        "scope": CHECKPOINT_SCOPE
        if checkpoint
        else INTERVAL_SCOPE
        if scenario == "interval_join" and batch_rows == BATCH_ROWS
        else SMALL_BATCH_SCOPE,
        "source_mode": "immutable-event-log-v1",
        "source_bindings": ["left", "right"]
        if scenario in ("join", "interval_join")
        else ["quotes.input", "reference.input"]
        if scenario == "asof_join"
        else ["input"],
    }


def stream_variant_cases(
    rows: int, *, checkpoint_duration: bool = False, backend: str = "calc-flow-stream"
) -> list[dict]:
    """Return small-batch cases and the explicitly paced checkpoint matrix."""

    cases = []
    for scenario in SMALL_BATCH_SCENARIOS:
        if scenario == "interval_join" and rows > INTERVAL_MAX_ROWS:
            continue
        for batch_rows, checkpoint in _stream_variant_dimensions(
            rows, checkpoint_duration
        ):
            cases.append(
                _stream_variant_case(rows, scenario, batch_rows, checkpoint, backend)
            )
    return cases


def _stream_variant_dimensions(rows: int, checkpoint_duration: bool) -> tuple:
    small = ((SMALL_BATCH_ROWS, False),)
    if str(rows) in CHECKPOINT_ROW_SCALES or checkpoint_duration:
        return (*small, (BATCH_ROWS, True), (SMALL_BATCH_ROWS, True))
    return small


def _stream_variant_case(
    rows: int,
    scenario: str,
    batch_rows: int,
    checkpoint: bool,
    backend: str = "calc-flow-stream",
) -> dict:
    suffix = f"batch-{batch_rows}" + (
        "/checkpoint-100ms-duration-recovery" if checkpoint else ""
    )
    return {
        "id": f"engines/{rows}/{backend}/{scenario}/{suffix}",
        "family": "engines",
        "backend": backend,
        "scenario": scenario,
        "rows": rows,
        "variant": "checkpoint-recovery" if checkpoint else "small-batch",
        **stream_dimensions(scenario, batch_rows, checkpoint),
    }


def polars_thread_count(case: dict) -> int:
    """Return the process-local Polars pool size for one catalog case."""

    backend = case.get("backend")
    if backend == "polars-1t":
        return 1
    return POLARS_THREADS if backend == "polars" else THREADS


def worker_thread_count(case: dict) -> int:
    """Return the Tokio worker count for one engine-matrix case."""

    if case.get("family") == "sparse-changelog":
        return case.get("tokio_threads", 1)
    if case.get("family") != "engines":
        return THREADS
    if case.get("backend") in ("calc-flow-sql-1t", "calc-flow-stream-1t"):
        return 1
    if case.get("backend") in ("calc-flow-sql", "calc-flow-stream"):
        return CALC_FLOW_THREADS
    if case.get("backend") == "datafusion":
        return DATAFUSION_THREADS
    return THREADS


def comparison_kind(case: dict, baseline_ids: frozenset[str] | None) -> str:
    """Classify one measured case against the baseline catalog membership.

    A case the baseline catalog never declared has no paired reference: the
    baseline wheel is functionally the candidate's engine for it, so gating
    the pair only measures same-runner noise. ``None`` means the baseline
    source is unavailable and every paired case keeps the interleaved gate.
    """

    if case.get("family") == CROSS_SECTION_FAMILY:
        return "interleaved"
    if not case["backend"].startswith("calc-flow"):
        return "external"
    if baseline_ids is None:
        return "interleaved"
    return "interleaved" if case["id"] in baseline_ids else "new"


def _measured_stream_case(
    backend: str, scenario: str, size: int, cap: int | None
) -> bool:
    """Whether one bounded native-stream scale stays in the measured catalog.

    ``cap is None`` means the catalog declared no cap, so every declared
    stream case is measured.
    """

    if cap is None:
        return True
    return not (
        backend.startswith("calc-flow-stream")
        and scenario in ("join", "asof_join", "window_sum")
        and size > cap
    )


def engine_cases(rows: int | None = None) -> list[dict]:
    sizes = ROW_SCALES if rows is None else (rows,)
    cases = [
        {
            "id": f"engines/{size}/{backend}/{scenario}",
            "family": "engines",
            "backend": backend,
            "scenario": scenario,
            "rows": size,
            "scope": (
                STREAM_SCOPE
                if backend.startswith("calc-flow-stream")
                else FINANCE_SCOPE
                if backend == "finance-python"
                else "execute-to-arrow"
            ),
        }
        for size in sizes
        for backend, scenarios in CAPABILITIES.items()
        for scenario in scenarios
        if scenario != "interval_join" or size <= INTERVAL_MAX_ROWS
        if _measured_stream_case(
            backend,
            scenario,
            size,
            (
                STREAM_ASOF_MAX_ROWS
                if scenario == "asof_join"
                else STREAM_WINDOW_MAX_ROWS
                if scenario == "window_sum"
                else STREAM_JOIN_MAX_ROWS
            ),
        )
    ]
    for case in cases:
        if case["scenario"] == "asof_join" and case["backend"] in (
            "calc-flow-sql-1t",
            "calc-flow-sql",
            "datafusion",
        ):
            case["reference_algorithm"] = "zero-tolerance-asof-equality-v1"
        if case["scenario"] == "interval_join":
            case["reference_algorithm"] = (
                "native-interval-v1"
                if case["backend"].startswith("calc-flow-stream")
                else "integer-second-offset-equality-v1"
            )
            if case["backend"].startswith("calc-flow-stream"):
                case.update(stream_dimensions("interval_join", BATCH_ROWS, False))
        if case["scenario"] == "filter" and case["backend"].startswith(
            "calc-flow-stream"
        ):
            case["execution"] = "symbolic-modulo-or-sql"
    return [
        *cases,
        *(
            case
            for size in sizes
            for backend in ("calc-flow-stream-1t", "calc-flow-stream")
            for case in stream_variant_cases(size, backend=backend)
        ),
    ]


def warm_cases(history: int) -> list[dict]:
    increments = (1, 4, 16, 64, 640, 6_400, 64_000) if history == 1_000_000 else (64,)
    return [
        {
            "id": f"warm/{history}/{append}/{scenario}",
            "family": "warm",
            "backend": "calc-flow-stream",
            "scenario": scenario,
            "rows": append,
            "history_rows": history,
            "entities": 1,
            "scope": "warm-enqueue-to-arrow",
        }
        for append in increments
        for scenario in ROLLING_CASES
    ]


def report_operator_cases() -> list[dict]:
    rows = report_operators.SCHEDULED_ROWS
    family = report_operators.SHARD_FAMILY
    return [
        {
            "id": f"{family}/{rows}/{backend}/{operator}",
            "family": family,
            "backend": backend,
            "scenario": operator,
            "scope": scope,
            "workload": report_operators.WORKLOAD_CONTRACT,
            "rows": rows,
            "entities": report_operators.SCHEDULED_ENTITIES,
            "chunk_ticks": report_operators.SCHEDULED_CHUNK_TICKS,
        }
        for operator in report_operators.OPERATORS
        for backend, scope in report_operators.BACKEND_SCOPES.items()
        if backend != report_operators.FINANCE_BACKEND
        or operator not in report_operators.NO_FINANCE_EQUIVALENT
    ]


def shards() -> list[dict]:
    return [
        *(
            {"id": f"python-{scale}", "family": "python", "scale": scale}
            for scale in LEGACY_SCALES
        ),
        *(
            {"id": f"{family}-{rows}", "family": family, "rows": rows}
            for family in ("engines", "warm")
            for rows in ROW_SCALES
        ),
        {
            "id": f"{report_operators.SHARD_FAMILY}-{report_operators.SCHEDULED_ROWS}",
            "family": report_operators.SHARD_FAMILY,
            "rows": report_operators.SCHEDULED_ROWS,
        },
        {
            "id": CROSS_SECTION_FAMILY,
            "family": CROSS_SECTION_FAMILY,
            "rows": CROSS_SECTION_ROWS,
        },
        *(
            {"id": family, "family": family}
            for family in ("rust", "lifecycle", CONNECTOR_FAMILY)
        ),
    ]


def get_shard(identifier: str) -> dict:
    for shard in shards():
        if shard["id"] == identifier:
            return shard
    raise ValueError(f"unknown benchmark shard: {identifier!r}")


def shard_cases(shard: dict) -> list[dict]:
    if shard["family"] == CONNECTOR_FAMILY:
        return connector_cases()
    if shard["family"] == CROSS_SECTION_FAMILY:
        return [
            {
                "id": f"{CROSS_SECTION_FAMILY}/{CROSS_SECTION_ROWS}/{ordering}",
                "family": CROSS_SECTION_FAMILY,
                "backend": "calc-flow-stream",
                "scenario": "cs_mean",
                "ordering": ordering,
                "rows": CROSS_SECTION_ROWS,
                "scope": "prepared-arrow-to-drained-arrow-v1",
            }
            for ordering in ("canonical", "disordered")
        ]
    if shard["family"] == report_operators.SHARD_FAMILY:
        return report_operator_cases()
    if shard["family"] == "engines":
        return engine_cases(shard["rows"])
    if shard["family"] == "warm":
        return warm_cases(shard["rows"])
    raise ValueError("legacy benchmark cases are discovered from their native runners")


_CatalogConstant = tuple[str, ...] | int | str | None

# A missing optional dimension may predate the feature. A declared dimension
# with an unreadable value cannot establish that a case was absent.
_OPTIONAL_DIMENSIONS = {
    "STREAM_CASES": tuple,
    "POLARS_CASES": tuple,
    "POLARS_SINGLE_THREAD_CASES": tuple,
    "FINANCE_CASES": tuple,
    "CAPABILITIES": tuple,
    "SMALL_BATCH_SCENARIOS": tuple,
    "CHECKPOINT_ROW_SCALES": tuple,
    "INTERVAL_MAX_ROWS": int,
    "SMALL_BATCH_ROWS": int,
    "BATCH_ROWS": int,
    "STREAM_SCOPE": str,
    "INTERVAL_SCOPE": str,
    "SMALL_BATCH_SCOPE": str,
    "CHECKPOINT_SCOPE": str,
}


def _baseline_catalog_constants(
    catalog_path: Path,
) -> dict[str, _CatalogConstant] | None:
    """Read the baseline catalog's declarative constants without executing code.

    Require typed dimensions and keep every paired case gated if a declaration
    cannot be resolved from the supported literals or earlier constants.
    """

    try:
        constants = _declarative_constants(catalog_path)
    except (OSError, SyntaxError, UnicodeError):
        return None
    required = ("ROW_SCALES", "SQL_CASES", "ROLLING_CASES")
    if any(not isinstance(constants.get(name), tuple) for name in required):
        return None
    if any(
        name in constants and type(constants[name]) is not expected
        for name, expected in _OPTIONAL_DIMENSIONS.items()
    ):
        return None
    if any(not scale.isdecimal() for scale in constants["ROW_SCALES"]):
        return None
    return constants


def _unknown_bindings(node: ast.AST) -> set[str]:
    """Keep module-level bindings of unsupported forms distinct from absence."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    names = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
            names.add(item.id)
        elif isinstance(item, ast.alias):
            if item.name == "*":
                names.update(_OPTIONAL_DIMENSIONS)
            else:
                names.add(item.asname or item.name.split(".")[0])
    return names


def _declarative_constants(path: Path) -> dict[str, _CatalogConstant]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants: dict[str, _CatalogConstant] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            constants.update(dict.fromkeys(_unknown_bindings(node)))
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and node.value is not None:
                constants[target.id] = _assigned_constant(
                    target.id, node.value, constants
                )
            else:
                constants.update(dict.fromkeys(_unknown_bindings(target)))
    return constants


def _assigned_constant(
    name: str, node: ast.expr, constants: dict[str, _CatalogConstant]
) -> _CatalogConstant:
    """Resolve a top-level value, keeping unknown assignments as ``None``."""

    if name == "CAPABILITIES":
        return _declarative_backend_names(node)
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    value = _declarative_tuple(node, constants)
    return _declarative_scalar(node) if value is None else value


def _declarative_backend_names(node: ast.expr) -> tuple[str, ...] | None:
    """Return the literal backend keys declared by ``CAPABILITIES``."""

    if not isinstance(node, ast.Dict):
        return None
    names = []
    for key in node.keys:
        if not isinstance(key, ast.Constant) or type(key.value) is not str:
            return None
        names.append(key.value)
    return tuple(names)


def _declarative_scalar(node: ast.expr) -> int | str | None:
    """Accept a literal string or integer assignment."""

    if isinstance(node, ast.Constant) and type(node.value) in (int, str):
        return node.value
    return None


def _declarative_tuple(
    node: ast.expr, constants: dict[str, _CatalogConstant]
) -> tuple[str, ...] | None:
    """Accept a literal string tuple or the catalog's derived forms."""

    try:
        literal = ast.literal_eval(node)
    except ValueError:
        literal = None
    if isinstance(literal, tuple) and all(isinstance(item, str) for item in literal):
        return literal
    sliced = _sliced_tuple(node, constants)
    if sliced is not None:
        return sliced
    return _powers_of_ten_tuple(node)


def _sliced_tuple(
    node: ast.expr, constants: dict[str, _CatalogConstant]
) -> tuple[str, ...] | None:
    """Match ``KNOWN_TUPLE[lower:upper]`` over already-parsed constants."""

    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    source = constants.get(node.value.id)
    if not isinstance(source, tuple):
        return None
    part = node.slice
    if not isinstance(part, ast.Slice):
        return None
    bounds = []
    for component in (part.lower, part.upper, part.step):
        if component is None:
            bounds.append(None)
            continue
        try:
            bounds.append(ast.literal_eval(component))
        except ValueError:
            return None
    lower, upper, step = bounds
    if step == 0 or any(v is not None and type(v) is not int for v in bounds):
        return None
    return tuple(source[lower:upper:step])


def _powers_of_ten_tuple(node: ast.expr) -> tuple[str, ...] | None:
    """Match ``tuple(10**power for power in range(start, stop))`` exactly."""

    generator = _generator_argument(node)
    if generator is None:
        return None
    power = _ten_to_name_power(generator.elt)
    if power is None:
        return None
    comprehension = generator.generators[0]
    if (
        not isinstance(comprehension.target, ast.Name)
        or power.id != comprehension.target.id
    ):
        return None
    bounds = _constant_range_bounds(comprehension.iter)
    if bounds is None:
        return None
    start, stop = bounds
    return tuple(str(10**exponent) for exponent in range(start, stop))


def _ten_to_name_power(node: ast.expr) -> ast.Name | None:
    """Match ``10 ** name`` and return the exponent variable."""

    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
        return None
    if not isinstance(node.left, ast.Constant) or node.left.value != 10:
        return None
    if not isinstance(node.right, ast.Name):
        return None
    return node.right


def _named_call(node: ast.expr, name: str, arity: int) -> ast.Call | None:
    """Match a bare ``name`` call with exactly ``arity`` positional arguments."""

    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    if node.func.id != name or node.keywords or len(node.args) != arity:
        return None
    return node


def _generator_argument(node: ast.expr) -> ast.GeneratorExp | None:
    """Return the sole generator argument of a ``tuple(...)`` call."""

    call = _named_call(node, "tuple", 1)
    if call is None:
        return None
    generator = call.args[0]
    if not isinstance(generator, ast.GeneratorExp) or len(generator.generators) != 1:
        return None
    comprehension = generator.generators[0]
    if comprehension.ifs or comprehension.is_async:
        return None
    return generator


def _constant_range_bounds(node: ast.expr) -> tuple[int, int] | None:
    """Match ``range(constant, constant)`` exactly."""

    call = _named_call(node, "range", 2)
    if call is None:
        return None
    try:
        start = ast.literal_eval(call.args[0])
        stop = ast.literal_eval(call.args[1])
    except ValueError:
        return None
    if isinstance(start, int) and isinstance(stop, int):
        return (start, stop)
    return None


def _baseline_cap(constants: dict[str, _CatalogConstant], name: str) -> int | None:
    value = constants.get(name)
    return value if type(value) is int else None


def _baseline_engine_columns(constants: dict[str, _CatalogConstant]) -> tuple:
    sql, rolling = constants["SQL_CASES"], constants["ROLLING_CASES"]
    stream = constants.get("STREAM_CASES", rolling)
    scope = constants.get("STREAM_SCOPE")
    if isinstance(scope, str) and scope != STREAM_SCOPE:
        stream = tuple(scenario for scenario in stream if scenario == "interval_join")
    declared = constants.get("CAPABILITIES", ())
    return (
        *((("calc-flow-sql-1t", sql),) if "calc-flow-sql-1t" in declared else ()),
        ("calc-flow-sql", sql),
        ("datafusion", sql),
        ("polars", constants.get("POLARS_CASES", sql)),
        ("polars-1t", constants.get("POLARS_SINGLE_THREAD_CASES", ())),
        *(
            (("calc-flow-stream-1t", stream),)
            if "calc-flow-stream-1t" in declared
            else ()
        ),
        ("calc-flow-stream", stream),
        ("ta-lib", rolling),
        ("finance-python", constants.get("FINANCE_CASES", ())),
    )


def _baseline_interval_matches(constants: dict, backend: str, scenario: str, rows: int):
    if scenario != "interval_join":
        return True
    if rows > constants.get("INTERVAL_MAX_ROWS", INTERVAL_MAX_ROWS):
        return False
    return (
        not backend.startswith("calc-flow-stream")
        or constants.get("INTERVAL_SCOPE") == INTERVAL_SCOPE
    )


def _baseline_standard_ids(constants: dict[str, _CatalogConstant]) -> set[str]:
    caps = {
        "asof_join": _baseline_cap(constants, "STREAM_ASOF_MAX_ROWS"),
        "window_sum": _baseline_cap(constants, "STREAM_WINDOW_MAX_ROWS"),
    }
    join_cap = _baseline_cap(constants, "STREAM_JOIN_MAX_ROWS")
    return {
        f"engines/{rows}/{backend}/{scenario}"
        for rows in constants["ROW_SCALES"]
        for backend, scenarios in _baseline_engine_columns(constants)
        for scenario in scenarios
        if _baseline_interval_matches(constants, backend, scenario, int(rows))
        if _measured_stream_case(
            backend,
            scenario,
            int(rows),
            caps.get(scenario, join_cap),
        )
    }


def _baseline_variant_dimensions_match(constants: dict, case: dict) -> bool:
    if case["scenario"] not in constants.get("SMALL_BATCH_SCENARIOS", ()):
        return False
    declared_rows = constants.get(
        "SMALL_BATCH_ROWS" if case["batch_rows"] == SMALL_BATCH_ROWS else "BATCH_ROWS"
    )
    if declared_rows != case["batch_rows"]:
        return False
    return case["scenario"] != "interval_join" or case["rows"] <= constants.get(
        "INTERVAL_MAX_ROWS", 0
    )


def _baseline_variant_scope_matches(constants: dict, case: dict) -> bool:
    if case["checkpoint_interval_millis"] is None:
        return constants.get("SMALL_BATCH_SCOPE") == SMALL_BATCH_SCOPE
    return constants.get("CHECKPOINT_SCOPE") == CHECKPOINT_SCOPE and str(
        case["rows"]
    ) in constants.get("CHECKPOINT_ROW_SCALES", ())


def _baseline_variant_ids(constants: dict[str, _CatalogConstant]) -> set[str]:
    backends = (
        *(
            ("calc-flow-stream-1t",)
            if "calc-flow-stream-1t" in constants.get("CAPABILITIES", ())
            else ()
        ),
        "calc-flow-stream",
    )
    return {
        case["id"]
        for rows in constants["ROW_SCALES"]
        for backend in backends
        for case in stream_variant_cases(int(rows), backend=backend)
        if _baseline_variant_dimensions_match(constants, case)
        if _baseline_variant_scope_matches(constants, case)
    }


def _baseline_engine_ids(constants: dict[str, _CatalogConstant]) -> frozenset[str]:
    return frozenset(
        _baseline_standard_ids(constants) | _baseline_variant_ids(constants)
    )


def _baseline_warm_ids(constants: dict[str, tuple[str, ...]]) -> frozenset[str]:
    scales = constants["ROW_SCALES"]
    dense = "1000000" in scales
    ids = set()
    for scale in scales:
        appends = (
            (1, 4, 16, 64, 640, 6_400, 64_000)
            if dense and scale == "1000000"
            else (64,)
        )
        for append in appends:
            for scenario in constants["ROLLING_CASES"]:
                ids.add(f"warm/{scale}/{append}/{scenario}")
    return frozenset(ids)


def _baseline_report_operator_ids(source: Path) -> frozenset[str] | None:
    path = source / "benchmarks" / "report_operator_cases.py"
    try:
        constants = _declarative_constants(path)
    except FileNotFoundError:
        return frozenset()
    except (OSError, SyntaxError, UnicodeError):
        return None
    return _matching_report_operator_ids(constants)


def _report_operator_dimensions(
    constants: dict[str, _CatalogConstant],
) -> tuple[int, int, int] | None:
    rows = constants.get("SCHEDULED_ROWS")
    entities = constants.get("SCHEDULED_ENTITIES")
    chunk_ticks = constants.get("SCHEDULED_CHUNK_TICKS")
    if any(
        type(value) is not int or value <= 0 for value in (rows, entities, chunk_ticks)
    ):
        return None
    return None if rows % entities else (rows, entities, chunk_ticks)


def _report_operator_names(constants: dict[str, _CatalogConstant]) -> set[str] | None:
    operators = set()
    for name in ("TIME_SERIES", "CROSS_SECTION", "ROW"):
        group = constants.get(name)
        if not isinstance(group, tuple) or any(
            not operator.strip() for operator in group
        ):
            return None
        operators.update(group)
    return operators


def _present_report_operator_labels(*values: _CatalogConstant | None) -> bool:
    return all(isinstance(value, str) and value.strip() for value in values)


def _matching_report_operator_ids(
    constants: dict[str, _CatalogConstant],
) -> frozenset[str] | None:
    contract = constants.get("WORKLOAD_CONTRACT")
    scopes = {
        report_operators.BATCH_BACKEND: constants.get("BATCH_SCOPE"),
        report_operators.STREAM_BACKEND: constants.get("STREAM_SCOPE"),
    }
    dimensions = _report_operator_dimensions(constants)
    operators = _report_operator_names(constants)
    if not _present_report_operator_labels(contract, *scopes.values()):
        return None
    if dimensions is None or operators is None:
        return None
    expected = (
        report_operators.SCHEDULED_ROWS,
        report_operators.SCHEDULED_ENTITIES,
        report_operators.SCHEDULED_CHUNK_TICKS,
    )
    if (contract, dimensions) != (report_operators.WORKLOAD_CONTRACT, expected):
        return frozenset()
    return frozenset(
        case["id"]
        for case in report_operator_cases()
        if case["scenario"] in operators
        and scopes.get(case["backend"]) == case["scope"]
    )


def baseline_case_ids(
    baseline_source: Path | None, shard: dict
) -> frozenset[str] | None:
    """Resolve the baseline catalog's case ids for one shard family."""

    if baseline_source is None or shard["family"] == CROSS_SECTION_FAMILY:
        return None
    if shard["family"] == report_operators.SHARD_FAMILY:
        return _baseline_report_operator_ids(baseline_source)
    catalog_path = baseline_source / "scripts" / "benchmark_suite" / "catalog.py"
    if not catalog_path.is_file():
        return None
    constants = _baseline_catalog_constants(catalog_path)
    if constants is None:
        return None
    if shard["family"] == "engines":
        return _baseline_engine_ids(constants)
    if shard["family"] == "warm":
        return _baseline_warm_ids(constants)
    return None
