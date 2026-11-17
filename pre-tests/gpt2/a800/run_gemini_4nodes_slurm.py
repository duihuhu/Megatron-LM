#!/usr/bin/env python3
"""Run four one-GPU Gemini nodes inside one Slurm Docker-exec allocation."""

import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import sysconfig
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--train-iters", type=int, default=5)
    parser.add_argument("--master-port", type=int, default=16123)
    parser.add_argument("--save-port", type=int, default=18123)
    parser.add_argument("--recovery-port", type=int, default=24123)
    args = parser.parse_args()
    if args.train_iters < 3:
        parser.error("Use at least three iterations to exercise successive async saves")

    job_id = os.environ.get("SLURM_JOB_ID", "")
    gpu_uuids = os.environ.get("SLURM_EXEC_GPU_UUIDS", "").split(",")
    if not job_id or len(gpu_uuids) != 4 or any(not gpu.startswith("GPU-") for gpu in gpu_uuids):
        parser.error("Run through Slurm exec with exactly four allocated GPUs")
    if len(set(gpu_uuids)) != 4:
        parser.error("The four allocated GPU UUIDs must be distinct")

    os.environ["TZ"] = "CST-8"
    time.tzset()
    repo = Path(__file__).resolve().parents[3]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path("/dev/shm") / f"gemini-async-4nodes-{job_id}"
    state = {
        "job_id": job_id,
        "status": "preparing",
        "physical_nodes": 1,
        "simulated_nodes": 4,
        "gpus_per_node": 1,
        "gpu_uuids": gpu_uuids,
        "train_iters": args.train_iters,
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(run_dir),
        "ports": {"master": args.master_port, "save": args.save_port, "recovery": args.recovery_port},
    }

    def update(status, **values):
        state.update(values)
        state["status"] = status
        state["updated_at"] = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).isoformat()
        temporary = run_dir / "status.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(run_dir / "status.json")
        print(f"{state['updated_at']} status={status}", flush=True)

    processes = []
    log_files = []

    def interrupt(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        env = os.environ.copy()
        # NGC's UCC must resolve the UCX shipped with HPC-X, rather than an
        # incompatible system libucs with the same soname.
        hpcx_libs = [str(path) for path in (
            Path("/opt/hpcx/ucx/lib"), Path("/opt/hpcx/ucc/lib")
        ) if path.is_dir()]
        env["LD_LIBRARY_PATH"] = ":".join(hpcx_libs + [env.get("LD_LIBRARY_PATH", "")])
        env.update({
            "NNODES": "4",
            "MASTER_PORT": str(args.master_port),
            "GEMINI_REPLICAS_BASE_PORT": str(args.save_port),
            "GEMINI_REPLICAS_RECOVERY_BASE_PORT": str(args.recovery_port),
            "PRINT_CMD": "0",
            "PYTHONUNBUFFERED": "1",
        })
        update("preflight")
        with (run_dir / "preflight.log").open("w") as stream:
            subprocess.run(
                [sys.executable, "-c", "import torch; import transformer_engine.pytorch; "
                 "print('PyTorch and Transformer Engine imports passed:', torch.__version__)"],
                cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True,
            )

        update("building_native")
        build = repo / "megatron/core/dist_checkpointing/strategies/build_gemini_replicas.sh"
        with (run_dir / "build.log").open("w") as stream:
            subprocess.run(["bash", str(build)], cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

        native_path = build.parent / ("gemini_replicas_native" + sysconfig.get_config_var("EXT_SUFFIX"))
        spec = importlib.util.spec_from_file_location("gemini_replicas_native", native_path)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        if not native.GeminiReplicasNative.async_save_gil_safe():
            raise RuntimeError("The rebuilt Gemini native extension lacks async-save support")
        state["native_module"] = str(native_path)

        # Each logical node owns 100 ports in the Gemini listener namespace.
        ports = [args.master_port]
        ports += [base + rank * 100 for base in (args.save_port, args.recovery_port) for rank in range(4)]
        probes = []
        try:
            for port in ports:
                probe = socket.socket()
                probes.append(probe)
                probe.bind(("0.0.0.0", port))
        finally:
            for probe in probes:
                probe.close()

        launcher = repo / "pre-tests/gpt2/a800/test_335M_gemini_replicas.sh"
        commands = []
        for rank in range(4):
            command = [
                "bash", str(launcher), str(rank), str(rank), "save",
                "--train-iters", str(args.train_iters),
                "--pipeline-model-parallel-size", "4",
                "--distributed-timeout-minutes", "5",
                "--logging-level", "20",
                "--save", str(checkpoint_dir),
                "--tensorboard-dir", str(run_dir / "tensorboard"),
            ]
            commands.append(command)
            stream = (run_dir / f"node-{rank}.log").open("w")
            log_files.append(stream)
            processes.append(subprocess.Popen(
                command, cwd=run_dir, env=env, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True,
            ))
        (run_dir / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        update("training", node_pids=[process.pid for process in processes])

        while True:
            codes = [process.poll() for process in processes]
            failed = [(rank, code) for rank, code in enumerate(codes) if code not in (None, 0)]
            if failed:
                raise RuntimeError(f"Gemini node process failed: {failed}; inspect node-N.log")
            if all(code == 0 for code in codes):
                break
            time.sleep(1)

        missing = []
        for rank in range(4):
            text = (run_dir / f"node-{rank}.log").read_text(errors="replace")
            if "GEMINI async save submitted" not in text or "GEMINI async save completed" not in text:
                missing.append(rank)
        if missing:
            raise RuntimeError(f"Missing async-save submission/completion evidence for ranks {missing}")
        update("completed", node_exit_codes=[0] * 4)
        return 0
    except BaseException as error:
        update("interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed", error=str(error))
        return 1
    finally:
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
        for stream in log_files:
            stream.close()


if __name__ == "__main__":
    sys.exit(main())
