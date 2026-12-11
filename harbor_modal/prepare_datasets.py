#!/usr/bin/env python3
"""Deterministically build Stage 1 Docker manifests (50 tasks) and checkout selected tasks.

Outputs:
  - manifests/maxxbench_89.json   (all 89 MaxxBench tasks for VKR)
  - manifests/maxxbench_20.json   (20 diverse Stage 1 MaxxBench tasks)
  - manifests/tb3_15.json         (15 diverse fast Stage 1 Terminal-Bench 3.0 tasks)
  - manifests/tb_science_15.json  (15 diverse fast Stage 1 Terminal-Bench-Science tasks)
  - manifests/stage1_docker_50.json (combined 50-task manifest)
"""
from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

ROOT = Path("/Users/tyrell/Projects/hse/ttc-coding-study/harbor_modal")
DATASETS_DIR = ROOT / "datasets"
MANIFESTS_DIR = ROOT / "manifests"
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_TB_SCIENCE = {
    "duan-thesis",
    "hysteretic-aquifer-control",
}


def stable_rank(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def build_maxxbench_manifests() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tasks_root = DATASETS_DIR / "maxxbench" / "tasks"
    all_tasks: List[Dict[str, Any]] = []
    for p in sorted(tasks_root.iterdir()):
        if not p.is_dir() or not (p / "task.toml").exists():
            continue
        cfg = tomllib.loads((p / "task.toml").read_text(encoding="utf-8"))
        meta = cfg.get("metadata", {})
        env = cfg.get("environment", {})
        ver = cfg.get("verifier", {})
        df_path = p / "environment" / "Dockerfile"
        df_text = df_path.read_text(encoding="utf-8") if df_path.exists() else ""
        from_line = next(
            (l.strip() for l in df_text.splitlines() if l.strip().startswith("FROM ")), ""
        )
        all_tasks.append(
            {
                "benchmark": "maxxbench",
                "tier": 4,
                "task_id": p.name,
                "task_dir": str(p.resolve()),
                "language": meta.get("language", "unknown"),
                "category": meta.get("category", "unknown"),
                "repository_url": meta.get("repository_url", ""),
                "display_title": meta.get("display_title", p.name),
                "cpus": min(2, int(env.get("cpus", 2))),
                "memory_mb": min(8192, int(env.get("memory_mb", 4096))),
                "network_mode": cfg.get("agent", {}).get("network_mode", "no-network"),
                "verifier_mode": ver.get("environment_mode", "separate"),
                "artifacts": cfg.get("artifacts", ["/logs/artifacts/model.patch"]),
                "verifier_collect": ver.get("collect", []),
                "uses_mars_base": "mars-base" in from_line,
                "from_image": from_line,
            }
        )

    # Stratified deterministic selection of 20 tasks across languages & unique repos.
    # Prefer fast shared mars-base image so Modal caches base layer across almost all tasks.
    quotas = {"python": 6, "go": 6, "typescript": 5, "javascript": 2, "rust": 1}
    selected: List[Dict[str, Any]] = []
    used_repos: set[str] = set()
    used_ids: set[str] = set()

    for lang, q in quotas.items():
        pool = [t for t in all_tasks if t["language"] == lang]
        # Prefer mars-base first, then bugfix/enhancement diversity, then deterministic hash
        pool.sort(
            key=lambda t: (
                0 if t["uses_mars_base"] else 1,
                0 if t["category"] != "feature_request" else 1,
                stable_rank("maxxbench_stage1_v1", t["task_id"]),
            )
        )
        picked = 0
        # First pass: distinct repositories
        for t in pool:
            if picked >= q:
                break
            repo = t["repository_url"] or t["task_id"]
            if repo in used_repos:
                continue
            selected.append(t)
            used_repos.add(repo)
            used_ids.add(t["task_id"])
            picked += 1
        # Second pass if needed
        for t in pool:
            if picked >= q:
                break
            if t["task_id"] in used_ids:
                continue
            selected.append(t)
            used_ids.add(t["task_id"])
            picked += 1

    selected.sort(key=lambda t: (t["language"], t["task_id"]))
    return all_tasks, selected


async def fetch_tb3_candidates() -> List[Dict[str, Any]]:
    repo = DATASETS_DIR / "terminal_bench_3"
    names = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "--name-only", "HEAD:tasks"], text=True
    ).splitlines()
    base = "https://huggingface.co/datasets/harborframework/terminal-bench-3.0/raw/main/tasks"
    sem = asyncio.Semaphore(20)

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        async def get(url: str) -> str:
            async with sem:
                for _ in range(3):
                    try:
                        r = await client.get(url)
                        if r.status_code == 200:
                            return r.text
                        if r.status_code == 404:
                            return ""
                    except Exception:
                        await asyncio.sleep(0.5)
                return ""

        tomls, dfs, tdfs = await asyncio.gather(
            asyncio.gather(*[get(f"{base}/{n}/task.toml") for n in names]),
            asyncio.gather(*[get(f"{base}/{n}/environment/Dockerfile") for n in names]),
            asyncio.gather(*[get(f"{base}/{n}/tests/Dockerfile") for n in names]),
        )

    rows: List[Dict[str, Any]] = []
    heavy_tokens = (
        "torch", "cuda", "tensorflow", "jax", "playwright", "odoo", "coqorg",
        "vllm", "micromamba", "condaforge", "miniforge", "eclipse-temurin", "fedora",
        "docker-compose", "chromium", "qemu", "ovmf", "edk2", "freecad", "rustup",
        "cargo build", "texlive", "opam", "elan", "lean", "sglang",
    )
    for n, t, df, tdf in zip(names, tomls, dfs, tdfs):
        if not t or not df or not tdf:
            continue
        cfg = tomllib.loads(t)
        meta = cfg.get("metadata", {})
        env = cfg.get("environment", {})
        ver = cfg.get("verifier", {})
        if env.get("gpus", 0) > 0:
            continue
        low_both = (df + "\n" + tdf).lower()
        if any(tok in low_both for tok in heavy_tokens):
            continue
        if "arg base_image" in tdf.lower():
            continue
        if int(env.get("memory_mb", 4096)) > 8192:
            continue
        if len(df.splitlines()) > 40 or len(tdf.splitlines()) > 45:
            continue
        # Check for docker-compose in environment/
        env_files = subprocess.check_output(
            ["git", "-C", str(repo), "ls-tree", "--name-only", f"HEAD:tasks/{n}/environment"],
            text=True,
        ).splitlines()
        if any("compose" in f.lower() for f in env_files):
            continue
        from_line = next(
            (l.strip() for l in df.splitlines() if l.strip().startswith("FROM ")), ""
        )
        # Prefer simple single-stage python/ubuntu/debian/node/bun images
        if " as " in from_line.lower():
            continue
        rows.append(
            {
                "benchmark": "terminal_bench_3",
                "tier": 3,
                "task_id": n,
                "task_dir": str((repo / "tasks" / n).resolve()),
                "rel_path": f"tasks/{n}",
                "category": meta.get("category", "unknown"),
                "subcategory": meta.get("subcategory", ""),
                "cpus": min(2, int(env.get("cpus", 2))),
                "memory_mb": min(4096, int(env.get("memory_mb", 4096))),
                "network_mode": cfg.get("agent", {}).get("network_mode", "default"),
                "verifier_mode": ver.get("environment_mode", "separate"),
                "artifacts": cfg.get("artifacts", []),
                "verifier_collect": ver.get("collect", []),
                "df_lines": len(df.splitlines()),
                "tdf_lines": len(tdf.splitlines()),
                "from_image": from_line,
            }
        )

    # Stratified selection of 15 across categories
    quotas = {
        "Software": 5,
        "Operations": 3,
        "Science": 3,
        "Security": 2,
        "ML": 1,
        "Media": 1,
    }
    selected: List[Dict[str, Any]] = []
    used: set[str] = set()
    for cat, q in quotas.items():
        pool = [r for r in rows if r["category"] == cat]
        pool.sort(
            key=lambda r: (
                0 if "python:3." in r["from_image"] or "slim" in r["from_image"] else 1,
                r["df_lines"] + r["tdf_lines"],
                stable_rank("tb3_stage1_v1", r["task_id"]),
            )
        )
        for r in pool[:q]:
            selected.append(r)
            used.add(r["task_id"])

    # Fill to 15 if any category had fewer
    if len(selected) < 15:
        rem = [r for r in rows if r["task_id"] not in used]
        rem.sort(key=lambda r: (r["df_lines"], stable_rank("tb3_stage1_v1", r["task_id"])))
        for r in rem[: 15 - len(selected)]:
            selected.append(r)
            used.add(r["task_id"])

    selected.sort(key=lambda r: (r["category"], r["task_id"]))
    return selected


async def fetch_tb_science_candidates() -> List[Dict[str, Any]]:
    repo = DATASETS_DIR / "terminal_bench_science"
    files = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", "HEAD:tasks"], text=True
    ).splitlines()
    task_paths = sorted(
        set(f.rsplit("/task.toml", 1)[0] for f in files if f.endswith("/task.toml"))
    )
    base = "https://raw.githubusercontent.com/harbor-framework/terminal-bench-science/main/tasks"
    sem = asyncio.Semaphore(20)

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        async def get(url: str) -> str:
            async with sem:
                for _ in range(3):
                    try:
                        r = await client.get(url)
                        if r.status_code == 200:
                            return r.text
                        if r.status_code == 404:
                            return ""
                    except Exception:
                        await asyncio.sleep(0.5)
                return ""

        tomls, dfs, tdfs = await asyncio.gather(
            asyncio.gather(*[get(f"{base}/{p}/task.toml") for p in task_paths]),
            asyncio.gather(*[get(f"{base}/{p}/environment/Dockerfile") for p in task_paths]),
            asyncio.gather(*[get(f"{base}/{p}/tests/Dockerfile") for p in task_paths]),
        )

    heavy_tokens = (
        "torch", "cuda", "tensorflow", "jax", "r-base", "rscript", "cran",
        "conda", "mamba", "julia", "terminal-bench-science-lfs", "huggingface",
        "gfortran", "openmpi", "cmake", "rustup", "cargo", "rdkit", "cantera",
        "openmm", "amber", "gromacs", "lammps", "fenics", "dolfin", "dealii",
        "geant4", "root-cern", "pythia", "astropy", "healpy",
    )
    rows: List[Dict[str, Any]] = []
    for p, t, df, tdf in zip(task_paths, tomls, dfs, tdfs):
        parts = p.split("/")
        domain = parts[0]
        task_id = parts[-1]
        if task_id in EXCLUDED_TB_SCIENCE:
            continue
        if not t or not df or not tdf:
            continue
        cfg = tomllib.loads(t)
        env = cfg.get("environment", {})
        ver = cfg.get("verifier", {})
        if env.get("gpus", 0) > 0:
            continue
        low_both = (df + "\n" + tdf).lower()
        if any(tok in low_both for tok in heavy_tokens):
            continue
        if "arg base_image" in tdf.lower():
            continue
        if int(env.get("memory_mb", 4096)) > 8192:
            continue
        if len(df.splitlines()) > 35 or len(tdf.splitlines()) > 35:
            continue
        from_line = next(
            (l.strip() for l in df.splitlines() if l.strip().startswith("FROM ")), ""
        )
        if " as " in from_line.lower():
            continue
        if not ("python:3." in from_line or "ubuntu:" in from_line or "debian:" in from_line):
            continue
        rows.append(
            {
                "benchmark": "terminal_bench_science",
                "tier": 3,
                "task_id": task_id,
                "task_dir": str((repo / "tasks" / p).resolve()),
                "rel_path": f"tasks/{p}",
                "domain": domain,
                "field": parts[1] if len(parts) > 2 else "",
                "cpus": min(2, int(env.get("cpus", 2))),
                "memory_mb": min(4096, int(env.get("memory_mb", 4096))),
                "network_mode": cfg.get("agent", {}).get("network_mode", "default"),
                "verifier_mode": ver.get("environment_mode", "separate"),
                "artifacts": cfg.get("artifacts", []),
                "verifier_collect": ver.get("collect", []),
                "df_lines": len(df.splitlines()),
                "tdf_lines": len(tdf.splitlines()),
                "from_image": from_line,
            }
        )

    # 3 tasks from each of the 5 scientific domains = 15 tasks
    domains = [
        "earth-sciences",
        "engineering-sciences",
        "life-sciences",
        "mathematical-sciences",
        "physical-sciences",
    ]
    selected: List[Dict[str, Any]] = []
    used: set[str] = set()
    for dom in domains:
        pool = [r for r in rows if r["domain"] == dom]
        pool.sort(
            key=lambda r: (
                0 if "python:3." in r["from_image"] else 1,
                r["df_lines"] + r["tdf_lines"],
                stable_rank("tbs_stage1_v1", r["task_id"]),
            )
        )
        for r in pool[:3]:
            selected.append(r)
            used.add(r["task_id"])

    if len(selected) < 15:
        rem = [r for r in rows if r["task_id"] not in used]
        rem.sort(key=lambda r: (r["df_lines"], stable_rank("tbs_stage1_v1", r["task_id"])))
        for r in rem[: 15 - len(selected)]:
            selected.append(r)
            used.add(r["task_id"])

    selected.sort(key=lambda r: (r["domain"], r["task_id"]))
    return selected


def sparse_checkout_repo(repo_dir: Path, rel_paths: List[str]) -> None:
    subprocess.run(
        ["git", "-C", str(repo_dir), "sparse-checkout", "init", "--cone"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "sparse-checkout", "set", *rel_paths],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "checkout", "HEAD"],
        check=True,
    )


async def download_tb3_via_http(selected: List[Dict[str, Any]]) -> None:
    """Download selected TB3 tasks cleanly via HF HTTP (avoids git HTTP/2 framing drops)."""
    repo = DATASETS_DIR / "terminal_bench_3"
    sem = asyncio.Semaphore(16)
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        tasks_to_dl = []
        for item in selected:
            rel_dir = item["rel_path"]
            files = subprocess.check_output(
                ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", f"HEAD:{rel_dir}"],
                text=True,
            ).splitlines()
            for f in files:
                # Skip solution/ and cheat/ to save bandwidth and guarantee zero leakage
                if f.startswith("solution/") or f.startswith("cheat/"):
                    continue
                dst = repo / rel_dir / f
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                url = f"https://huggingface.co/datasets/harborframework/terminal-bench-3.0/resolve/main/{rel_dir}/{f}"
                tasks_to_dl.append((url, dst))

        print(f"Downloading {len(tasks_to_dl)} files for {len(selected)} TB3 tasks via HTTPS...")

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

        await asyncio.gather(*[dl_one(u, d) for u, d in tasks_to_dl])


async def main() -> None:
    mb_all, mb_20 = build_maxxbench_manifests()
    tb3_15, tbs_15 = await asyncio.gather(
        fetch_tb3_candidates(),
        fetch_tb_science_candidates(),
    )

    assert len(mb_all) == 89, f"Expected 89 maxxbench tasks, got {len(mb_all)}"
    assert len(mb_20) == 20, f"Expected 20 maxxbench selected, got {len(mb_20)}"
    assert len(tb3_15) == 15, f"Expected 15 tb3 selected, got {len(tb3_15)}"
    assert len(tbs_15) == 15, f"Expected 15 tb_science selected, got {len(tbs_15)}"
    for item in tbs_15:
        assert item["task_id"] not in EXCLUDED_TB_SCIENCE

    (MANIFESTS_DIR / "maxxbench_89.json").write_text(json.dumps(mb_all, indent=2) + "\n")
    (MANIFESTS_DIR / "maxxbench_20.json").write_text(json.dumps(mb_20, indent=2) + "\n")
    (MANIFESTS_DIR / "tb3_15.json").write_text(json.dumps(tb3_15, indent=2) + "\n")
    (MANIFESTS_DIR / "tb_science_15.json").write_text(json.dumps(tbs_15, indent=2) + "\n")
    (MANIFESTS_DIR / "stage1_docker_50.json").write_text(
        json.dumps(mb_20 + tb3_15 + tbs_15, indent=2) + "\n"
    )

    print("=== SELECTED MAXXBENCH (20) ===")
    print("Languages:", dict(collections.Counter(t["language"] for t in mb_20)))
    for t in mb_20:
        print(f"  [{t['language']:10s}] {t['task_id']:42s} ({t['category']})")

    print("\n=== SELECTED TB3 (15) ===")
    print("Categories:", dict(collections.Counter(t["category"] for t in tb3_15)))
    for t in tb3_15:
        print(f"  [{t['category']:10s}] {t['task_id']:36s} df={t['df_lines']:2d} tdf={t['tdf_lines']:2d} {t['from_image'][:45]}")

    print("\n=== SELECTED TB-SCIENCE (15) ===")
    print("Domains:", dict(collections.Counter(t["domain"] for t in tbs_15)))
    for t in tbs_15:
        print(f"  [{t['domain']:22s}] {t['task_id']:36s} df={t['df_lines']:2d} tdf={t['tdf_lines']:2d} {t['from_image'][:45]}")

    # Materialize selected TB-Science via sparse-checkout and TB3 via HTTPS
    print("\nSparse-checking out 15 TB-Science tasks...")
    sparse_checkout_repo(
        DATASETS_DIR / "terminal_bench_science",
        [t["rel_path"] for t in tbs_15],
    )
    await download_tb3_via_http(tb3_15)

    # Verify all 50 task directories exist with instruction.md, environment/Dockerfile, tests/test.sh
    for item in mb_20 + tb3_15 + tbs_15:
        td = Path(item["task_dir"])
        assert (td / "instruction.md").is_file(), f"Missing instruction.md in {td}"
        assert (td / "environment" / "Dockerfile").is_file(), f"Missing env Dockerfile in {td}"
        assert (td / "tests" / "test.sh").is_file(), f"Missing tests/test.sh in {td}"
    print("\nALL 50 STAGE 1 DOCKER TASKS MATERIALIZED & VERIFIED!")


if __name__ == "__main__":
    asyncio.run(main())
