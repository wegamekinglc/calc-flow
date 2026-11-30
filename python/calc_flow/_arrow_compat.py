"""Apply the upstream CVE-2023-47248 mitigation on affected PyArrow releases."""

from __future__ import annotations

from importlib import import_module


def patch_legacy_pyarrow() -> None:
    import pyarrow as pa

    extension_type = getattr(pa, "PyExtensionType", None)
    # PyArrow 14.0.1 added set_auto_load and disabled pickle loading by default.
    if extension_type is not None and not hasattr(extension_type, "set_auto_load"):
        import_module("pyarrow_hotfix")
