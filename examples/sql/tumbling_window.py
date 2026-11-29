"""Calculate fixed-width windows synchronously over a complete input."""

from __future__ import annotations

import pyarrow as pa

from examples._paired import check_windows, tumbling_window


def main() -> None:
    result, batches = tumbling_window()
    bars = result.collect(pa.concat_tables(batches))
    check_windows(bars)
    print(bars.to_pydict())


if __name__ == "__main__":
    main()
