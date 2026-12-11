#!/usr/bin/env python3
"""Bootstrap datasets inside Modal orchestrator container and run run_modal_eval.py."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

VOL = Path("/vol")
CODE_ROOT = VOL / "code"
DATASETS_DIR = VOL / "datasets"


async def materialize_datasets(manifest_path: Path) -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. MaxxBench (shallow clone from GitHub — ~3s on Modal US network)
    mb_dir = DATASETS_DIR / "maxxbench"
    if not (mb_dir / "tasks" / "vulture-persistent-analysis-cache" / "task.toml").is_file():
        t0 = time.monotonic()
        print("[BOOTSTRAP] Cloning unlap-labs/maxxbench...", flush=True)
        if mb_dir.exists():
            subprocess.run(["rm", "-rf", str(mb_dir)], check=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/unlap-labs/maxxbench.git", str(mb_dir)],
            check=True,
        )
        print(f"[BOOTSTRAP] MaxxBench cloned in {time.monotonic()-t0:.1f}s", flush=True)
    else:
        print("[BOOTSTRAP] MaxxBench already cached on /vol/datasets", flush=True)

    # 2. Terminal-Bench-Science (sparse checkout ONLY selected tasks)
    tbs_items = [m for m in manifest if m["benchmark"] == "terminal_bench_science"]
    tbs_dir = DATASETS_DIR / "terminal_bench_science"
    tbs_missing = [
        m for m in tbs_items if not (tbs_dir / m["rel_path"] / "task.toml").is_file()
    ]
    if tbs_missing:
        t0 = time.monotonic()
        print(f"[BOOTSTRAP] Sparse-checking out {len(tbs_items)} TB-Science tasks...", flush=True)
        if not (tbs_dir / ".git").is_dir():
            if tbs_dir.exists():
                subprocess.run(["rm", "-rf", str(tbs_dir)], check=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--no-checkout",
                    "https://github.com/harbor-framework/terminal-bench-science.git",
                    str(tbs_dir),
                ],
                check=True,
            )
        rel_paths = [m["rel_path"] for m in tbs_items]
        subprocess.run(["git", "-C", str(tbs_dir), "sparse-checkout", "init", "--cone"], check=True)
        subprocess.run(["git", "-C", str(tbs_dir), "sparse-checkout", "set", *rel_paths], check=True)
        subprocess.run(["git", "-C", str(tbs_dir), "checkout", "HEAD"], check=True)
        print(f"[BOOTSTRAP] TB-Science ready in {time.monotonic()-t0:.1f}s", flush=True)
    else:
        print("[BOOTSTRAP] TB-Science already cached on /vol/datasets", flush=True)

    # 3. Terminal-Bench 3.0 (blobless tree + fast HTTPS download of selected tasks)
    tb3_items = [m for m in manifest if m["benchmark"] == "terminal_bench_3"]
    tb3_dir = DATASETS_DIR / "terminal_bench_3"
    tb3_missing = [
        m for m in tb3_items if not (tb3_dir / m["rel_path"] / "tests" / "test.sh").is_file()
    ]
    if tb3_missing:
        t0 = time.monotonic()
        print(f"[BOOTSTRAP] Fetching {len(tb3_items)} TB3 tasks from HuggingFace...", flush=True)
        if not (tb3_dir / ".git").is_dir():
            if tb3_dir.exists():
                subprocess.run(["rm", "-rf", str(tb3_dir)], check=True)
            env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--no-checkout",
                    "https://huggingface.co/datasets/harborframework/terminal-bench-3.0",
                    str(tb3_dir),
                ],
                env=env,
                check=True,
            )

        to_dl = []
        for item in tb3_items:
            rel_dir = item["rel_path"]
            files = subprocess.check_output(
                ["git", "-C", str(tb3_dir), "ls-tree", "-r", "--name-only", f"HEAD:{rel_dir}"],
                text=True,
            ).splitlines()
            for f in files:
                if f.startswith("solution/") or f.startswith("cheat/"):
                    continue
                dst = tb3_dir / rel_dir / f
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                url = f"https://huggingface.co/datasets/harborframework/terminal-bench-3.0/resolve/main/{rel_dir}/{f}"
                to_dl.append((url, dst))

        sem = asyncio.Semaphore(24)
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            async def dl_one(url: str, dst: Path) -> None:
                async with sem:
                    for attempt in range(4):
                        try:
                            r = await client.get(url)
                            r.raise_for_status()
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(r.content)
                            return
                        except Exception as exc:
                            if attempt == 3:
                                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
                            await asyncio.sleep(1.0 * (attempt + 1))

            await asyncio.gather(*[dl_one(u, d) for u, d in to_dl])
        print(f"[BOOTSTRAP] TB3 downloaded ({len(to_dl)} files) in {time.monotonic()-t0:.1f}s", flush=True)
    else:
        print("[BOOTSTRAP] TB3 already cached on /vol/datasets", flush=True)

    # Sanity check all 50 task directories
    valid_ids = {(m["benchmark"], m["task_id"]) for m in manifest}
    for item in manifest:
        b = item["benchmark"]
        if b == "maxxbench":
            td = DATASETS_DIR / "maxxbench" / "tasks" / item["task_id"]
        elif b == "terminal_bench_3":
            td = DATASETS_DIR / "terminal_bench_3" / item["rel_path"]
        else:
            td = DATASETS_DIR / "terminal_bench_science" / item["rel_path"]
        assert (td / "instruction.md").is_file(), f"Missing instruction.md in {td}"
        assert (td / "environment" / "Dockerfile").is_file(), f"Missing env Dockerfile in {td}"
        assert (td / "tests" / "test.sh").is_file(), f"Missing tests/test.sh in {td}"
    print(f"[BOOTSTRAP] Verified all {len(manifest)} tasks on /vol/datasets!", flush=True)

    # Prune any records from replaced/removed tasks in /vol/runs/*.jsonl before resuming
    runs_dir = VOL / "runs"
    if runs_dir.is_dir():
        for jf in sorted(runs_dir.glob("*.jsonl")):
            kept_lines = []
            dropped = 0
            for raw in jf.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    d = json.loads(raw)
                    if (d.get("benchmark"), d.get("task_id")) in valid_ids:
                        kept_lines.append(raw)
                    else:
                        dropped += 1
                except Exception:
                    dropped += 1
            if dropped > 0:
                jf.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
                print(f"[BOOTSTRAP] Pruned {dropped} replaced-task records from {jf.name}", flush=True)


def main() -> None:
    manifest_path = CODE_ROOT / "harbor_modal" / "manifests" / "stage1_docker_50.json"
    asyncio.run(materialize_datasets(manifest_path))

    env = dict(os.environ)
    env["TTC_PROJECT_ROOT"] = str(CODE_ROOT)
    env["TTC_HARBOR_ROOT"] = str(VOL / "state")
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        str(CODE_ROOT / "harbor_modal" / "run_modal_eval.py"),
        "--manifest",
        str(manifest_path),
        "--datasets-root",
        str(DATASETS_DIR),
        *sys.argv[1:],
    ]
    print("[BOOTSTRAP] Launching:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    print(f"[BOOTSTRAP] run_modal_eval.py exited with rc={rc}", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
