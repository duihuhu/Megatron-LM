#!/usr/bin/env python3
"""Load the Gemini/Concord iteration-5 smoke tests, resume, then optionally clean up."""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import time


def checked_root(root):
    if not re.fullmatch(r"(?:gemini|concord)-async-4nodes-\d+", root.name):
        raise RuntimeError(f"Not a named async smoke-test checkpoint root: {root}")
    if not root.is_dir() or root.is_symlink() or root.resolve() != root:
        raise RuntimeError(f"Unexpected checkpoint root: {root}")
    tracker = root / "latest_checkpointed_iteration.txt"
    if tracker.read_text().strip() != "5":
        raise RuntimeError(f"Checkpoint tracker must remain at iteration 5: {tracker}")
    iteration = root / "iter_0000005"
    if not iteration.is_dir() or iteration.is_symlink() or iteration.resolve().parent != root:
        raise RuntimeError(f"Unexpected iteration directory: {iteration}")
    other_iterations = [path.name for path in root.glob("iter_*") if path != iteration]
    if other_iterations:
        raise RuntimeError(f"Unexpected additional checkpoints: {other_iterations}")
    unexpected = [path.name for path in root.iterdir()
                  if path.name not in {"latest_checkpointed_iteration.txt", "iter_0000005"}]
    if unexpected:
        raise RuntimeError(f"Unexpected files in checkpoint root: {unexpected}")
    return root


def stop_processes(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 8
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--gemini-checkpoint", required=True, type=Path)
    parser.add_argument("--concord-checkpoint", required=True, type=Path)
    parser.add_argument("--cleanup-after-load", action="store_true")
    args = parser.parse_args()
    checkpoint_roots = {
        "gemini": args.gemini_checkpoint.absolute(),
        "concord": args.concord_checkpoint.absolute(),
    }
    job_id = os.environ.get("SLURM_JOB_ID", "")
    uuids = os.environ.get("SLURM_EXEC_GPU_UUIDS", "").split(",")
    if not job_id or len(uuids) != 4 or len(set(uuids)) != 4 or any(not gpu.startswith("GPU-") for gpu in uuids):
        parser.error("Run through Slurm exec with exactly four allocated GPUs")

    os.environ["TZ"] = "CST-8"
    time.tzset()
    repo = Path(__file__).resolve().parents[3]
    log = args.run_dir.resolve()
    log.mkdir(parents=True, exist_ok=True)
    state = {
        "job_id": job_id,
        "status": "preparing",
        "physical_nodes": 1,
        "simulated_nodes": 4,
        "gpus_per_node": 1,
        "gpu_uuids": uuids,
        "loaded_iteration": 5,
        "resume_through_iteration": 6,
        "scheduler_source": "checkpoint",
        "cleanup_requested": args.cleanup_after_load,
        "schemes": {},
    }

    def update(status, **values):
        state.update(values)
        state["status"] = status
        state["updated_at"] = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).isoformat()
        temporary = log / "status.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(log / "status.json")
        print(f"{state['updated_at']} status={status}", flush=True)

    def interrupted(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    processes = []
    streams = []
    try:
        env = os.environ.copy()
        hpcx = [str(path) for path in (
            Path("/opt/hpcx/ucx/lib"), Path("/opt/hpcx/ucc/lib")
        ) if path.is_dir()]
        env["LD_LIBRARY_PATH"] = ":".join(hpcx + [env.get("LD_LIBRARY_PATH", "")])
        env.update({
            "NNODES": "4", "PRINT_CMD": "0", "PYTHONUNBUFFERED": "1",
            "CONCORD_ASYNC_SAVE": "0", "CONCORD_ASYNC_PARITY": "0",
            "CONCORD_RECOVERY_ASYNC_PARITY": "0",
        })
        update("preflight")
        for scheme in checkpoint_roots:
            root = checked_root(checkpoint_roots[scheme])
            prefix = "gemini_replicas" if scheme == "gemini" else "concord"
            for rank in range(4):
                main_files = list((root / "iter_0000005").rglob(f"{prefix}_main_rank{rank}.pt"))
                if len(main_files) != 1 or main_files[0].stat().st_size == 0:
                    raise RuntimeError(f"Expected one nonempty {scheme} main file for rank {rank}")
        strategies = repo / "megatron/core/dist_checkpointing/strategies"
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        for module in ("gemini_replicas_native", "concord_native"):
            extension = strategies / (module + suffix)
            if not extension.is_file() or extension.stat().st_size == 0:
                raise RuntimeError(f"Native extension is absent or empty: {extension}")
        with (log / "preflight.log").open("w") as stream:
            subprocess.run(
                [sys.executable, "-c", "import torch; import transformer_engine.pytorch; "
                 "print('PyTorch/Transformer Engine imports passed:', torch.__version__)"],
                cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True,
            )

        for scheme in ("gemini", "concord"):
            root = checked_root(checkpoint_roots[scheme])
            scheme_log = log / scheme
            scheme_log.mkdir(exist_ok=True)
            phase_env = env.copy()
            if scheme == "gemini":
                launcher = repo / "pre-tests/gpt2/a800/test_335M_gemini_replicas.sh"
                phase_env.update({
                    "MASTER_PORT": "16323", "GEMINI_REPLICAS_BASE_PORT": "18323",
                    "GEMINI_REPLICAS_RECOVERY_BASE_PORT": "24323",
                })
                ports = [16323] + [base + rank * 100 for base in (18323, 24323) for rank in range(4)]
                extra = []
            else:
                launcher = repo / "pre-tests/gpt2/a800/test_335M_concord.sh"
                phase_env.update({"MASTER_PORT": "16423", "CONCORD_BASE_PORT": "27400"})
                ports = [16423] + list(range(27400, 27404))
                extra = ["--concord-n", "4"]
            probes = []
            try:
                for port in ports:
                    probe = socket.socket()
                    probes.append(probe)
                    probe.bind(("0.0.0.0", port))
            finally:
                for probe in probes:
                    probe.close()

            state["schemes"][scheme] = {"checkpoint_root": str(root), "status": "loading"}
            update(f"loading_{scheme}")
            processes = []
            streams = []
            commands = []
            for rank in range(4):
                command = [
                    "bash", str(launcher), str(rank), str(rank), "load",
                    "--load", str(root), "--train-iters", "6",
                    "--use-checkpoint-opt_param-scheduler",
                    "--pipeline-model-parallel-size", "4",
                    "--distributed-timeout-minutes", "5", "--logging-level", "20",
                    "--num-workers", "0",
                    "--save-interval", "100000",
                    "--tensorboard-dir", str(scheme_log / "tensorboard"),
                    *extra,
                ]
                commands.append(command)
                stream = (scheme_log / f"node-{rank}.log").open("w")
                streams.append(stream)
                processes.append(subprocess.Popen(
                    command, cwd=scheme_log, env=phase_env, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True,
                ))
            (scheme_log / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
            while True:
                codes = [process.poll() for process in processes]
                failed = [(rank, code) for rank, code in enumerate(codes) if code not in (None, 0)]
                if failed:
                    raise RuntimeError(f"{scheme} ordinary load failed: {failed}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(1)
            for stream in streams:
                stream.close()
            streams = []
            node_zero = (scheme_log / "node-0.log").read_text(errors="replace")
            node_last = (scheme_log / "node-3.log").read_text(errors="replace")
            loaded = re.search(r"successfully loaded checkpoint from [^\n]*at iteration 5\b", node_zero)
            trained = re.search(r"iteration\s+6/\s+6\s*\|[^\n]*consumed samples:\s+96\b", node_last)
            if not loaded or not trained:
                raise RuntimeError(f"{scheme}: missing iteration-5 load or iteration-6 resumed training evidence")
            checked_root(checkpoint_roots[scheme])
            state["schemes"][scheme].update({
                "status": "verified", "node_exit_codes": codes,
                "load_evidence": loaded.group(0), "resume_evidence": trained.group(0),
                "optimizer_and_rng_load_requested": True,
            })
            update(f"{scheme}_verified")

        # Delete only the two named test roots after BOTH ordinary loads pass.
        if args.cleanup_after_load:
            roots = [checked_root(root) for root in checkpoint_roots.values()]
            cleanup = []
            for root in roots:
                size = sum(path.stat().st_blocks * 512 for path in root.rglob("*")
                           if path.is_file() and not path.is_symlink())
                cleanup.append({"path": str(root), "released_bytes": size})
            (log / "cleanup-final-planned.json").write_text(json.dumps(cleanup, indent=2) + "\n")
            update("cleaning_final_checkpoints")
            for root in roots:
                shutil.rmtree(root)
            if any(root.exists() for root in roots):
                raise RuntimeError("A checkpoint root still exists after cleanup")
            state["cleanup"] = cleanup
            state["released_final_bytes"] = sum(item["released_bytes"] for item in cleanup)
            (log / "cleanup-final.json").write_text(json.dumps(cleanup, indent=2) + "\n")
        update("completed")
        return 0
    except BaseException as error:
        update("interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed",
               error=str(error))
        return 1
    finally:
        stop_processes(processes)
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    sys.exit(main())
