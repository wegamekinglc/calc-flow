"""Use the aligned stream fixture for both revisions of the filter."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch


def main() -> None:
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parents[1] / "stream-filter-20261219" / "final"))
    import measure

    measure.OUT = Path.cwd() / "target" / "filter-next" / "results"
    if len(sys.argv) == 1:
        measure.CASES = ("stream", "sql", "mixed", "price", "polars")
        # The paired driver launches its own file for each child.
        with patch.object(measure, "__file__", str(here)):
            measure.main()
        return

    lifecycle = measure.lifecycle

    def aligned(label, side, root, info):
        # Only lifecycle uses the side to select a fixture. The prior study
        # used a different input layout on its historical base. Keep the
        # worker's real side and binary digest for identity verification.
        layout = "candidate" if label == "stream" else side
        lifecycle(label, layout, root, info)

    with patch.object(measure, "lifecycle", aligned):
        measure.worker(*sys.argv[1:])


if __name__ == "__main__":
    main()
