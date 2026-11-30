"""Launch one host's NCCL/EFA smoke workers with the same transport profile."""
from pathlib import Path
import os
import signal
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'pre-tests/gpt2/aliyun_l20'))
from runtime_platform import configure_aws

master, node, port = sys.argv[1:]
env = configure_aws(os.environ, master)
command = [sys.executable, '-m', 'torch.distributed.run', '--nnodes', '4', '--nproc_per_node', '8',
           '--node_rank', node, '--master_addr', master, '--master_port', port,
           str(Path(__file__).with_name('nccl_probe.py'))]
child = subprocess.Popen(command, env=env, start_new_session=True)
def stop(*unused):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, stop)
try:
    result = child.wait(timeout=210)
finally:
    stop()
raise SystemExit(result)
