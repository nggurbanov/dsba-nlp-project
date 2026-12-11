"""Shared loader for analysis rounds. Reads handoff pack v1.1 aggregates (read-only)."""
import os
from pathlib import Path
import pandas as pd

PACK = Path(os.environ.get("PACK", Path(__file__).resolve().parents[1] / "data" / "pack_v1"))
EVAL, TAX = PACK / "closed_models_eval", PACK / "error_taxonomy"
SINGLE = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
DOCKER = ["maxxbench", "terminal_bench_3", "terminal_bench_science"]


def load(name):
    return pd.read_csv(EVAL / name)


def pick(df, **kw):
    """Filter rows by exact column values."""
    for k, v in kw.items():
        df = df[df[k] == v]
    return df
