"""Exact pytest nodes and checkout bytes for reviewed oracle changes."""

from __future__ import annotations

from scripts.benchmark_suite.catalog import LEGACY_SCALES

SYMBOLIC_SUPPORT_SHA256 = (
    "ed5f917ac167a31ca29e28e31c362dd2795ab9b045db136b060ed3426bcd03f9"
)

# calc-flow-python-v2026.12.13 -> untimed value checks in 8058bd0c, 46ded18c,
# 872331b6, 5a6c8f54 and a2321c79. Each pair is in baseline, candidate order.
_ARRAY_SUPPORT = (
    "8899c389850ac600c1bf9c9310a28da56ed641505f3970c35f298747e0865aef",
    "f793115e40dfb0203402608ee3281300d95c73d266f6cdb04057ff949ee2730f",
)
_STREAM_SOURCE = "067565aaad2abe397a781b331ff25de43af4d58be26baad4323e383eaa5409c0"
_STREAM_ORACLE = "5c54407bde1fb0835b79dc4984776e9fe63d100d12f6047f3875533b51cb49a4"
_DATAFUSION_SOURCE = "c3fc3b3916209146650badb4c6089c6d49571a458e7e0c94fda8fe5071884a5e"
_DATAFUSION_ORACLE = "e88c87149c4c2d0278198f6515ceef1478865c8585d5ed417bc1a734b8492813"
ORACLE_HASHES = {
    "benchmarks/test_array_kernel.py": {
        "source": (
            "792c2e0b68eec99924ad24b3ca860e6115c2ba57824e720de622dabad9702cf3",
            "93adbded3615ab815a20ad83e3fb9c43a1b497b7c6e7e9918adacaf9367b65f2",
        ),
        "array_support": _ARRAY_SUPPORT,
    },
    "benchmarks/test_array_plan.py": {
        "source": (
            "49c798c1b45e65dcb642e4eadaed94f8eaac842fdfbb087578e9cc51f1dd2ef0",
            "0fed40fa0e8412386bf4e0b8bbe0d527f40f16ad231333bb0d5520f82cc222b9",
        ),
        "array_support": _ARRAY_SUPPORT,
    },
    "benchmarks/test_array_provider.py": {
        "source": (
            "35d7aba0515e4335440b5e103d483479c989d813afe32111f7f5e9f85d12352d",
            "fa1794bcd8698f6956bf5b5ff9b9e1ab78a2df5ce2224188d9e1ccbf529ba80b",
        ),
        "array_support": _ARRAY_SUPPORT,
    },
    "benchmarks/test_datafusion.py": {
        "source": (
            "3e1ba0775fe6d81581c302fba3f3f1f59eb56e253867fd5e6703f3b610ac8451",
            _DATAFUSION_SOURCE,
        ),
        "datafusion_oracles": (
            None,  # This module did not exist in the release checkout.
            _DATAFUSION_ORACLE,
        ),
    },
    "benchmarks/test_runtime.py": {
        "source": (
            "799db982cd9059abea97f5fa8e8bf424689537e4ebc8870b7ec17466eec1dd7d",
            "b59c14d2d992545a4dbc610c56e3dfd2a975fafa9285b6b69ca41207df73a00f",
        ),
    },
    "benchmarks/test_stream_operators.py": {
        "source": (
            "37a04983f632c5b680101240528564b45ae8d977a85e714013a3002245735e80",
            _STREAM_SOURCE,
        ),
        "warm_stream": (
            "be98dcdb8945ea6733e4d9ddcf3ff5f5db15a5d48871618fd973826c4a34c83e",
        )
        * 2,
        "rolling_indicator_comparison": (
            "225b6bf13b4b7f337ceecf5579a3b7f54f99ab758b072185088507d7ab16b81a",
        )
        * 2,
        "report_operator_oracles": (_STREAM_ORACLE,) * 2,
    },
    "benchmarks/test_symbolic_baseline.py": {
        "source": (
            "7001c9da8376288d8257862fbd35da0a0f2efdec17bcb3e84aaf2f2dfaba5935",
            "7e0c9810ccfc973ecf51a596a449f5735371418a563ff22f4918da1599d97215",
        ),
        "symbolic_support": (SYMBOLIC_SUPPORT_SHA256,) * 2,
    },
}

# calc-flow-python-v2026.12.17 -> 32d3d90f added only the cs_winsorize
# oracle. None of the stream scenarios invoke it, even outside the timer.
STREAM_ORACLE_HASHES = {
    **ORACLE_HASHES["benchmarks/test_stream_operators.py"],
    "source": (_STREAM_SOURCE,) * 2,
    "report_operator_oracles": (
        _STREAM_ORACLE,
        "19d536e75d98c8cd8d61eff7ab2ad9abe5599c32ec02d2784b7b2d60c470ff70",
    ),
}
STREAM_OPERATOR_CASES = frozenset(
    "benchmarks/test_stream_operators.py::test_stream_operator_lifecycle"
    f"[{scale}-{scenario}]"
    for scale in LEGACY_SCALES
    for scenario in (
        "expression",
        "sql",
        "rolling_state",
        "rolling_scan_64",
        "rolling_scan_256",
        "cross_section",
        "window_aggregate",
        "stream_join",
        "stream_asof_join",
    )
)


# calc-flow-python-v2026.12.17 -> 8d1fc7ab made post-timing assertions
# explicit. The tests still time only plan.execute with the same inputs.
DATAFUSION_ORACLE_HASHES = {
    "source": (_DATAFUSION_SOURCE,) * 2,
    "datafusion_oracles": (
        _DATAFUSION_ORACLE,
        "de727e74eb02d31c0dd173ab7044f93cab5502d482c2529bfd3f496308db34d7",
    ),
}
DATAFUSION_CASES = frozenset(
    f"benchmarks/test_datafusion.py::test_{node}"
    for scale in LEGACY_SCALES
    for node in (
        f"projection_and_calculated_column[{scale}]",
        f"filter_selectivity[{scale}]",
        f"group_by_aggregation[{scale}]",
        f"join_cardinality[{scale}]",
        f"window_function[{scale}]",
        f"builtin_versus_registered_udf[{scale}-builtin]",
        f"builtin_versus_registered_udf[{scale}-registered_udf]",
        f"execution_configuration[{scale}-1024-1]",
        f"execution_configuration[{scale}-8192-2]",
        f"repeated_compiled_plan_execution[{scale}]",
    )
)


def _python_nodes(scale: str):
    for suite, scope in (
        ("kernel", "backend_kernel"),
        ("plan", "plan_end_to_end"),
        ("provider", "provider_boundary"),
    ):
        for workload in (
            "elementwise",
            "mean",
            "matrix_multiplication",
            "transpose_reshape_diagnostic" if suite == "plan" else "transpose_reshape",
        ):
            for backend in ("numpy", "jax"):
                yield (
                    f"benchmarks/test_array_{suite}.py::test_{scope}"
                    f"[{scale}-array_{workload}-{backend}]"
                )
    for node in (
        f"projection_twenty_derived_columns[{scale}]",
        f"sce05_row_local_milestone_pair[{scale}]",
        f"sce08_temporal_milestone_pair[{scale}]",
        f"sce16_exponential_indicator_pair[{scale}]",
        f"sce14_cross_domain_sharing_pair[{scale}]",
        f"multi_stage_rolling_sharing_pair[{scale}]",
        f"rolling_temporal_features[{scale}]",
        f"cross_section_rank_and_zscore[{scale}]",
        f"table_matmul[{scale}-numpy]",
        f"table_matmul[{scale}-jax]",
    ):
        yield f"benchmarks/test_symbolic_baseline.py::test_{node}"
    yield f"benchmarks/test_runtime.py::test_graph_fan_out[{scale}]"


ORACLE_CASES = {
    "python": STREAM_OPERATOR_CASES
    | DATAFUSION_CASES
    | frozenset(name for scale in LEGACY_SCALES for name in _python_nodes(scale)),
    "lifecycle": frozenset(
        {
            "benchmarks/test_symbolic_baseline.py::"
            "test_stream_window_checkpoint_and_recovery[standard]"
        }
    ),
}
