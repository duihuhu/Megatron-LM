#!/usr/bin/env python3
"""Exercise BasicEC and ECCheck async saves and ordinary loads on four Slurm GPUs."""

import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import time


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


def inspect_generation(root, iteration, scheme):
    directory = root / f"iter_{iteration:07d}"
    if directory.is_symlink() or directory.resolve().parent != root:
        raise RuntimeError(f"Unexpected checkpoint path: {directory}")
    for rank in range(4):
        main = list(directory.rglob(f"{scheme}_main_rank{rank}.pt"))
        if len(main) != 1 or not main[0].stat().st_size:
            raise RuntimeError(f"Missing {scheme} main file for iteration {iteration}, rank {rank}")
    files = [path for path in directory.rglob("*") if path.is_file()]
    return {"iteration": iteration, "files": len(files),
            "bytes": sum(path.stat().st_size for path in files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--train-iters", default=5, type=int)
    parser.add_argument("--schemes", nargs="+", choices=("basic_ec", "eccheck"),
                        default=["basic_ec", "eccheck"])
    args = parser.parse_args()
    uuids = os.environ.get("SLURM_EXEC_GPU_UUIDS", "").split(",")
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if (not job_id or len(uuids) != 4 or len(set(uuids)) != 4
            or any(not value.startswith("GPU-") for value in uuids)):
        parser.error("Run through Slurm exec with exactly four allocated GPUs")
    if args.train_iters < 3:
        parser.error("At least three iterations are required")
    repo = Path(__file__).resolve().parents[3]
    log = args.run_dir.resolve()
    log.mkdir(parents=True, exist_ok=True)
    os.environ["TZ"] = "CST-8"
    time.tzset()
    state = {"job_id": job_id, "physical_nodes": 1, "simulated_nodes": 4,
             "gpus_per_node": 1, "gpu_uuids": uuids, "train_iters": args.train_iters,
             "repo": str(repo), "checkpoint_storage": "/dev/shm", "schemes": {}}

    def update(status, **values):
        state.update(values)
        state["status"] = status
        state["updated_at"] = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))).isoformat()
        temporary = log / "status.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(log / "status.json")
        print(f"{state['updated_at']} status={status}", flush=True)

    def interrupted(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    processes, streams = [], []
    try:
        env = os.environ.copy()
        hpcx = [str(path) for path in (Path("/opt/hpcx/ucx/lib"), Path("/opt/hpcx/ucc/lib"))
                if path.is_dir()]
        env["LD_LIBRARY_PATH"] = ":".join(hpcx + [env.get("LD_LIBRARY_PATH", "")])
        env.update({"NNODES": "4", "PRINT_CMD": "0", "PYTHONUNBUFFERED": "1",
                    "BASIC_EC_ASYNC_SAVE": "1", "ECCHECK_ASYNC_SAVE": "1",
                    "OMP_NUM_THREADS": "2"})
        update("preflight")
        if shutil.disk_usage("/dev/shm").free < 40 * 1024**3:
            raise RuntimeError("Need at least 40 GiB free in container /dev/shm")
        with (log / "preflight.log").open("w") as stream:
            subprocess.run([sys.executable, "-c",
                            "import torch; import transformer_engine.pytorch; "
                            "print('torch', torch.__version__); "
                            "print('allocated GPU count', torch.cuda.device_count()); "
                            "assert torch.cuda.device_count() == 4"],
                           cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        strategies = repo / "megatron/core/dist_checkpointing/strategies"
        for scheme in args.schemes:
            scheme_log = log / scheme
            scheme_log.mkdir(exist_ok=True)
            root = Path(f"/dev/shm/{scheme}-async-4nodes-{job_id}").resolve()
            if root.exists():
                raise RuntimeError(f"Refusing to reuse an existing checkpoint root: {root}")
            result = {"checkpoint_dir": str(root), "generations": {}}
            state["schemes"][scheme] = result
            update(f"building_{scheme}")
            build = strategies / ("setup_simple_basic_ec.py" if scheme == "basic_ec" else "setup_simple.py")
            with (scheme_log / "build.log").open("w") as stream:
                subprocess.run([sys.executable, str(build), "build_ext", "--inplace"],
                               cwd=strategies, env=env, stdout=stream, stderr=subprocess.STDOUT,
                               check=True)
            module_name = scheme + "_native"
            native_path = strategies / (module_name + sysconfig.get_config_var("EXT_SUFFIX"))
            spec = importlib.util.spec_from_file_location(module_name, native_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            native = getattr(module, "BasicECNative" if scheme == "basic_ec" else "ECCHECKNative")
            if not native.async_save_gil_safe():
                raise RuntimeError("Native async GIL capability is absent")
            result["native_module"] = str(native_path)
            phase_env = env.copy()
            phase_env.update({"MASTER_PORT": "16523" if scheme == "basic_ec" else "16623",
                              "BASIC_EC_BASE_PORT": "28000", "ECCHECK_BASE_PORT": "30000"})
            launcher = repo / f"pre-tests/gpt2/a800/test_335M_{scheme}.sh"
            extra = ["--basic-ec-rs-k", "2"] if scheme == "basic_ec" else []

            def collect_and_prune():
                tracker = root / "latest_checkpointed_iteration.txt"
                if not tracker.exists():
                    return
                latest = int(tracker.read_text().strip())
                for iteration in range(1, latest + 1):
                    key = str(iteration)
                    if key not in result["generations"]:
                        result["generations"][key] = inspect_generation(root, iteration, scheme)
                    directory = root / f"iter_{iteration:07d}"
                    if iteration < latest and directory.exists():
                        # Only committed generations belonging to this new job may be removed.
                        if directory.is_symlink() or directory.resolve().parent != root:
                            raise RuntimeError(f"Unexpected prune path: {directory}")
                        shutil.rmtree(directory)

            for phase in ("save", "load"):
                phase_log = scheme_log / phase
                phase_log.mkdir(exist_ok=True)
                processes, streams, commands = [], [], []
                update(f"{phase}_{scheme}")
                for rank in range(4):
                    command = ["bash", str(launcher), str(rank), str(rank), phase,
                               "--train-iters", str(args.train_iters + (phase == "load")),
                               "--pipeline-model-parallel-size", "4",
                               "--distributed-timeout-minutes", "3", "--logging-level", "20",
                               "--num-workers", "0", "--tensorboard-dir", str(phase_log / "tensorboard"),
                               *extra]
                    if phase == "save":
                        command += ["--save", str(root)]
                    else:
                        command += ["--load", str(root), "--use-checkpoint-opt_param-scheduler",
                                    "--save-interval", "100000"]
                    commands.append(command)
                    stream = (phase_log / f"node-{rank}.log").open("w")
                    streams.append(stream)
                    processes.append(subprocess.Popen(command, cwd=phase_log, env=phase_env,
                                                      stdout=stream, stderr=subprocess.STDOUT,
                                                      start_new_session=True))
                (phase_log / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
                deadline = time.monotonic() + 900
                while True:
                    codes = [process.poll() for process in processes]
                    failed = [(rank, code) for rank, code in enumerate(codes) if code not in (None, 0)]
                    if failed:
                        raise RuntimeError(f"{scheme} {phase} ranks failed: {failed}")
                    if phase == "save":
                        collect_and_prune()
                    if all(code == 0 for code in codes):
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{scheme} {phase} exceeded 15 minutes")
                    time.sleep(1)
                for stream in streams:
                    stream.close()
                streams = []
                if phase == "save":
                    collect_and_prune()
                    evidence = []
                    for rank in range(4):
                        text = (phase_log / f"node-{rank}.log").read_text(errors="replace")
                        label = "BASICEC" if scheme == "basic_ec" else "ECCHECK"
                        submitted = [int(value) for value in re.findall(
                            rf"{label} async save submitted iteration=(\d+)", text)]
                        completed = re.findall(
                            rf"{label} async save completed iteration=(\d+) background_s=([\d.]+) wait_s=([\d.]+)", text)
                        if submitted != list(range(1, args.train_iters + 1)) or [int(x[0]) for x in completed] != submitted:
                            raise RuntimeError(f"Incomplete async evidence on {scheme} rank {rank}")
                        evidence.append({"rank": rank, "submitted": submitted, "completed": completed})
                    result["async_evidence"] = evidence
                    if (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(args.train_iters):
                        raise RuntimeError("Unexpected checkpoint tracker")
                else:
                    text = (phase_log / "node-0.log").read_text(errors="replace")
                    if not re.search(rf"successfully loaded checkpoint .*iteration {args.train_iters}", text):
                        raise RuntimeError("Missing successful ordinary-load evidence")
                    # Megatron prints training metrics on the final pipeline rank.
                    progress_log = (phase_log / "node-3.log").read_text(errors="replace")
                    if not re.search(rf"iteration\s+{args.train_iters + 1}\s*/\s*{args.train_iters + 1}\b", progress_log):
                        raise RuntimeError("Missing resumed training iteration")
                result[f"{phase}_exit_codes"] = codes
                update(f"{phase}_{scheme}_completed")
            result["retained_iteration"] = args.train_iters
            result["retained_bytes"] = inspect_generation(root, args.train_iters, scheme)["bytes"]
            result["status"] = "passed"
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
