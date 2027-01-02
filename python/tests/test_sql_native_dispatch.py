"""Priority and diagnostics at the single-pass symbolic SQL boundary."""

import pytest

from calc_flow import _native


@pytest.mark.parametrize(
    ("query", "expected", "probe"),
    [
        ("SELECT FROM", "bounded_over", _native._over_query),
        (
            "SELECT CF_ORDER_BOUNDED() FROM CF_OVER_BOUNDED()",
            "bounded_over",
            _native._over_query,
        ),
        (
            "SELECT CF_DISTINCT_BOUNDED() FROM CF_ORDER_BOUNDED()",
            "bounded_order",
            _native._order_query,
        ),
        (
            "SELECT * FROM CF_DISTINCT_BOUNDED('missing', 10, 123)",
            "distinct",
            _native._distinct_query,
        ),
        ("SELECT * FROM ASOF_JOIN()", "stream_asof_join", _native._asof_join_query),
        ("SELECT * FROM CF_INNER_JOIN()", "stream_join", _native._inner_join_query),
        ("SELECT * FROM CF_TUMBLE()", "window", _native._event_window_query),
    ],
)
def test_first_native_sql_error_preserves_the_original_probe(query, expected, probe):
    original = probe(query, ["a"])
    assert '"error"' in original
    assert _native._native_relation_query(query, ["a"]) == (expected, original)


@pytest.mark.parametrize(
    "query",
    [
        " SELECT * FROM a; ",
        "WITH t AS (SELECT * FROM a) SELECT * FROM t",
        "SELECT l.k FROM a l ASOF JOIN b r MATCH_CONDITION (l.ts >= r.ts) ON l.k = r.k",
    ],
)
def test_ordinary_sql_reaches_datafusion(query):
    assert _native._native_relation_query(query, ["a", "b"]) is None
