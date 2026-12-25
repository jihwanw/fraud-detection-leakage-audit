"""Guarded WRDS connector interface for acquisition scripts.

This project never opens WRDS directly. Set WRDS_CONNECT_ONCE to a Python file that exports
`connect()` and enforces one authentication attempt with a persistent block after any failure.
On the author's machine the policy-managed default is ~/PhD/code/wrds_connect_once.py.
Credentials remain inside that external connector and are never read or printed here.
"""
import importlib.util
import os
from pathlib import Path


def _connector_path() -> Path:
    configured = os.environ.get("WRDS_CONNECT_ONCE")
    path = Path(configured).expanduser() if configured else Path.home() / "PhD" / "code" / "wrds_connect_once.py"
    if not path.is_file():
        raise RuntimeError(
            "Guarded WRDS connector not found. Set WRDS_CONNECT_ONCE to a trusted Python file "
            "that exports connect(), permits one authentication attempt, and blocks retries after failure."
        )
    return path


def connect():
    path = _connector_path()
    spec = importlib.util.spec_from_file_location("project_wrds_connect_once", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load guarded WRDS connector: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "connect"):
        raise RuntimeError(f"Guarded WRDS connector has no connect() function: {path}")
    return module.connect()
