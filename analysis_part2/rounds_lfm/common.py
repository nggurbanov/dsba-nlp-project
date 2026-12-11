"""Shared loader for the LFM analysis rounds. Reads data/pack_lfm (eval_4model_8bench) read-only.
Set PACK_LFM to the pack root (folder that contains eval_4model_8bench/); PACK_V1 to pack v1 (for error taxonomy)."""
import os
from pathlib import Path
import pandas as pd

PACK = Path(os.environ.get("PACK_LFM", Path(__file__).resolve().parents[1] / "data" / "pack_lfm"))
EVAL = PACK / "eval_4model_8bench"
PACK_V1 = Path(os.environ.get("PACK_V1", Path(__file__).resolve().parents[1] / "data" / "pack_v1"))
SINGLE = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
DOCKER = ["maxxbench", "terminal_bench_3", "terminal_bench_science"]
SOL = "gpt-6.2-sol"
# (model, min effort, max effort) for the three small models, treated as equals
SMALL = [("gpt-6-luna", "none", "max"), ("muse-ember-1.1-free", "low", "max"), ("lfm-3-1.7b", "none", "high")]
SHORT = {"gpt-6-luna": "Luna", "muse-ember-1.1-free": "Ember", "lfm-3-1.7b": "LFM", SOL: "Sol"}


def load(name):
    return pd.read_csv(EVAL / name)


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def one(df, **kw):
    d = pick(df, **kw)
    return d.iloc[0] if len(d) == 1 else None
