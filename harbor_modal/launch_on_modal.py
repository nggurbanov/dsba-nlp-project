#!/usr/bin/env python3
"""Launch, monitor, and sync Modal-hosted Harbor/Pier evaluation runs cleanly from Mac."""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import List

import modal
from modal.config import config as modal_config

PROJECT_ROOT = Path("/Users/tyrell/Projects/hse/ttc-coding-study")
HARBOR_ROOT = PROJECT_ROOT / "harbor_modal"
JOBS_DIR = HARBOR_ROOT / "active_jobs"
MODAL_APP_NAME = "ttc-coding-study-harbor"
MODAL_VOLUME_NAME = "ttc-coding-study-runs"

BUNDLE_FILES = [
    "ttc_study/__init__.py",
    "ttc_study/schemas.py",
    "ttc_study/io_utils.py",
    "configs/models.yaml",
    "harbor_modal/manifests/stage1_docker_50.json",
    "harbor_modal/run_modal_eval.py",
    "harbor_modal/modal_bootstrap.py",
]


def build_code_bundle_gz(runner_only: bool = False) -> bytes:
    files = (
        [
            "harbor_modal/run_modal_eval.py",
            "harbor_modal/modal_bootstrap.py",
            "harbor_modal/manifests/stage1_docker_50.json",
        ]
        if runner_only
        else BUNDLE_FILES
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in files:
            p = PROJECT_ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing bundle file: {p}")
            tf.add(p, arcname=rel)
    return buf.getvalue()


def upload_small_file_chunked(sb: modal.Sandbox, data: bytes, remote_path: str, chunk_bytes: int = 3072) -> None:
    """Upload small file via tiny (<4.5KB) base64 chunks to avoid ISP >16KB uplink stalls."""
    sb.exec("bash", "-lc", f"mkdir -p $(dirname {shlex.quote(remote_path)}) && : > {shlex.quote(remote_path)}.b64").wait()
    b64 = base64.b64encode(data).decode("ascii")
    step = (chunk_bytes // 3) * 4
    for i in range(0, len(b64), step):
        part = b64[i : i + step]
        rc = sb.exec("bash", "-lc", f"printf %s {shlex.quote(part)} >> {shlex.quote(remote_path)}.b64").wait()
        if rc != 0:
            raise RuntimeError(f"Chunk upload failed at offset {i} with rc={rc}")
    rc = sb.exec(
        "bash",
        "-lc",
        f"base64 -d {shlex.quote(remote_path)}.b64 > {shlex.quote(remote_path)} && rm -f {shlex.quote(remote_path)}.b64",
    ).wait()
    if rc != 0:
        raise RuntimeError(f"Base64 decode failed on {remote_path} with rc={rc}")


def cmd_launch(args: argparse.Namespace) -> int:
    redivo_key = os.environ.get("REDIVO_AI_API_KEY", "").strip()
    if not redivo_key:
        raise RuntimeError("REDIVO_AI_API_KEY must be set in environment.")
    tok_id = modal_config.get("token_id")
    tok_sec = modal_config.get("token_secret")
    if not tok_id or not tok_sec:
        raise RuntimeError("Modal token_id/token_secret not found in active profile.")

    bundle_gz = b"" if args.reuse_code else build_code_bundle_gz(runner_only=args.update_runner_only)
    if bundle_gz:
        print(f"Built code bundle: {len(bundle_gz)} bytes gzipped (runner_only={args.update_runner_only})", flush=True)
    else:
        print("Reusing cached /vol/code on Modal Volume (0 bytes upload)", flush=True)

    app = modal.App.lookup(MODAL_APP_NAME, create_if_missing=True)
    vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

    # Secrets are passed ONLY to this trusted orchestrator container, NEVER to agent/verifier sandboxes!
    orch_secret = modal.Secret.from_dict(
        {
            "REDIVO_AI_API_KEY": redivo_key,
            "MODAL_TOKEN_ID": tok_id,
            "MODAL_TOKEN_SECRET": tok_sec,
        }
    )

    t0 = time.monotonic()
    sb = modal.Sandbox.create(
        "sh",
        "-c",
        "while [ ! -f /tmp/start.sh ]; do sleep 0.2; done; bash /tmp/start.sh; rc=$?; sync; exit $rc",
        app=app,
        image=modal.Image.debian_slim(python_version="3.11"),
        secrets=[orch_secret],
        volumes={"/vol": vol},
        cpu=2,
        memory=4096,
        timeout=args.timeout,
    )
    print(f"Booted orchestrator sandbox {sb.object_id} in {time.monotonic()-t0:.2f}s", flush=True)

    if bundle_gz:
        upload_small_file_chunked(sb, bundle_gz, "/tmp/code_bundle.tar.gz")
        rc = sb.exec(
            "bash",
            "-lc",
            "mkdir -p /vol/code /vol/logs /vol/state /vol/runs /vol/smoke_runs && tar -xzf /tmp/code_bundle.tar.gz -C /vol/code && rm -f /tmp/code_bundle.tar.gz",
        ).wait()
        if rc != 0:
            sb.terminate()
            raise RuntimeError(f"Failed extracting code bundle on orchestrator (rc={rc})")
        print("Uploaded and extracted code bundle onto /vol/code", flush=True)
    else:
        sb.exec("bash", "-lc", "mkdir -p /vol/logs /vol/state /vol/runs /vol/smoke_runs").wait()

    job_name = args.job_name
    log_path = f"/vol/logs/{job_name}.log"
    status_path = f"/vol/logs/status_{job_name}.json"
    done_path = f"/vol/logs/done_{job_name}.json"
    out_dir = f"/vol/{args.remote_output_subdir}"

    eval_args = [
        "--output-dir",
        out_dir,
        "--spend-file",
        "/vol/state/modal_spend.json",
        "--status-file",
        status_path,
        "--runs",
        args.runs,
        "--concurrency",
        str(args.concurrency),
        "--llm-concurrency",
        str(args.llm_concurrency),
        "--build-concurrency",
        str(args.build_concurrency),
        "--max-turns",
        str(args.max_turns),
        "--agent-timeout",
        str(args.agent_timeout),
        "--max-modal-spend",
        str(args.max_modal_spend),
    ]
    if args.benchmarks:
        eval_args.extend(["--benchmarks", args.benchmarks])
    if args.tasks:
        eval_args.extend(["--tasks", args.tasks])

    quoted_args = " ".join(shlex.quote(a) for a in eval_args)
    clean_cmd = f"rm -f {shlex.quote(out_dir)}/*.jsonl" if args.clean_output else ":"
    start_script = f"""#!/bin/bash
set -uo pipefail
exec >> {shlex.quote(log_path)} 2>&1
echo "=== ORCHESTRATOR START $(date -u +%FT%TZ) job={job_name} ==="
{clean_cmd}
apt-get update -qq && apt-get install -y -qq git curl >/dev/null
pip install -q modal httpx pyyaml
echo "=== DEPS READY $(date -u +%FT%TZ) ==="
python3 -u /vol/code/harbor_modal/modal_bootstrap.py {quoted_args}
RC=$?
echo "=== ORCHESTRATOR END $(date -u +%FT%TZ) rc=$RC ==="
printf '{{"job":"%s","rc":%d,"finished_at":"%s"}}\\n' "{job_name}" "$RC" "$(date -u +%FT%TZ)" > {shlex.quote(done_path)}
sync
exit $RC
"""
    upload_small_file_chunked(sb, start_script.encode("utf-8"), "/tmp/start.sh.tmp")
    sb.exec("bash", "-lc", "chmod +x /tmp/start.sh.tmp && mv /tmp/start.sh.tmp /tmp/start.sh").wait()

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "job_name": job_name,
        "sandbox_id": sb.object_id,
        "remote_output_subdir": args.remote_output_subdir,
        "log_path": log_path,
        "status_path": status_path,
        "done_path": done_path,
        "launched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": eval_args,
    }
    (JOBS_DIR / f"{job_name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"LAUNCHED job '{job_name}' in Modal Sandbox {sb.object_id}!", flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    meta_path = JOBS_DIR / f"{args.job_name}.json"
    if not meta_path.is_file():
        print(f"No job record found at {meta_path}")
        return 1
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sb_id = meta["sandbox_id"]
    sb = modal.Sandbox.from_id(sb_id)
    poll = sb.poll()
    print(f"Job: {args.job_name} | Sandbox: {sb_id} | poll={poll} ({'RUNNING' if poll is None else f'EXITED({poll})'})", flush=True)
    if poll is None:
        # Read small tail & status directly from live sandbox
        p_st = sb.exec("bash", "-lc", f"cat {shlex.quote(meta['status_path'])} 2>/dev/null || echo '{{}}'", timeout=20)
        st = p_st.stdout.read().strip()
        p_log = sb.exec("bash", "-lc", f"tail -n {args.lines} {shlex.quote(meta['log_path'])} 2>/dev/null || true", timeout=20)
        log = p_log.stdout.read()
        print("--- STATUS JSON ---")
        print(st)
        print(f"--- LAST {args.lines} LOG LINES ---")
        print(log)
    else:
        # Sandbox exited -> volume committed! Pull tiny status & log tail via modal volume get
        tmp_dir = HARBOR_ROOT / "tmp_status"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for remote_rel in (
            f"logs/status_{args.job_name}.json",
            f"logs/done_{args.job_name}.json",
            f"logs/{args.job_name}.log",
        ):
            subprocess.run(
                ["/opt/homebrew/bin/modal", "volume", "get", "--force", MODAL_VOLUME_NAME, remote_rel, str(tmp_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        for fn in (f"status_{args.job_name}.json", f"done_{args.job_name}.json"):
            fp = tmp_dir / fn
            if fp.is_file():
                print(f"--- {fn} ---")
                print(fp.read_text(encoding="utf-8").strip())
        lp = tmp_dir / f"{args.job_name}.log"
        if lp.is_file():
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"--- LAST {args.lines} LOG LINES (total {len(lines)}) ---")
            print("\n".join(lines[-args.lines :]))
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    # Download remote subdir from Modal Volume via modal volume get (R2 HTTPS — super fast!)
    tmp_dl = HARBOR_ROOT / "tmp_sync"
    tmp_dl.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["/opt/homebrew/bin/modal", "volume", "get", "--force", MODAL_VOLUME_NAME, args.remote_subdir, str(tmp_dl)],
        check=True,
    )
    src_root = tmp_dl / Path(args.remote_subdir).name
    if not src_root.exists():
        src_root = tmp_dl
    copied = 0
    for jf in sorted(src_root.glob("*.jsonl")):
        dst = local_dir / jf.name
        dst.write_bytes(jf.read_bytes())
        n_lines = sum(1 for _ in dst.open("r", encoding="utf-8"))
        print(f"Synced {jf.name} -> {dst} ({n_lines} records, {dst.stat().st_size:,} bytes)")
        copied += 1
    # Also pull modal_spend.json
    subprocess.run(
        ["/opt/homebrew/bin/modal", "volume", "get", "--force", MODAL_VOLUME_NAME, "state/modal_spend.json", str(HARBOR_ROOT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Synced {copied} JSONL files into {local_dir}")
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    meta_path = JOBS_DIR / f"{args.job_name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sb = modal.Sandbox.from_id(meta["sandbox_id"])
    sb.terminate()
    print(f"Terminated orchestrator sandbox {meta['sandbox_id']}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Modal-hosted Harbor/Pier Orchestrator CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("launch")
    p_l.add_argument("--job-name", required=True)
    p_l.add_argument("--remote-output-subdir", default="runs")
    p_l.add_argument("--benchmarks", default="")
    p_l.add_argument("--tasks", default="")
    p_l.add_argument("--runs", default="gpt-6.2-sol:xhigh:1:0.0,gpt-6-luna:none:4:0.7,gpt-6-luna:max:4:0.7")
    p_l.add_argument("--concurrency", type=int, default=30)
    p_l.add_argument("--llm-concurrency", type=int, default=24)
    p_l.add_argument("--build-concurrency", type=int, default=12)
    p_l.add_argument("--max-turns", type=int, default=28)
    p_l.add_argument("--agent-timeout", type=int, default=540)
    p_l.add_argument("--max-modal-spend", type=float, default=7.0)
    p_l.add_argument("--timeout", type=int, default=7200)
    p_l.add_argument("--reuse-code", action="store_true", help="Reuse /vol/code without uploading.")
    p_l.add_argument("--update-runner-only", action="store_true", help="Upload only updated run_modal_eval.py and manifest.")
    p_l.add_argument("--clean-output", action="store_true", help="Remove existing JSONL files in remote output dir before starting.")
    p_l.set_defaults(func=cmd_launch)

    p_s = sub.add_parser("status")
    p_s.add_argument("--job-name", required=True)
    p_s.add_argument("--lines", type=int, default=35)
    p_s.set_defaults(func=cmd_status)

    p_y = sub.add_parser("sync")
    p_y.add_argument("--remote-subdir", default="runs")
    p_y.add_argument("--local-dir", default=str(PROJECT_ROOT / "data" / "runs"))
    p_y.set_defaults(func=cmd_sync)

    p_k = sub.add_parser("kill")
    p_k.add_argument("--job-name", required=True)
    p_k.set_defaults(func=cmd_kill)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
