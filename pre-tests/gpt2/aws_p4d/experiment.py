"""AWS 14B saving parity overlap: local plan, bootstrap, prepare, preflight, run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pre-tests/gpt2/aliyun_l20'))
import cluster
from report_parity_overlap import publish

CACHE = ROOT / 'local/aws-a100-parity-20261119'


def arguments(run_id, extra=()):
    return cluster.make_parser().parse_args(['run', '--run-id', run_id,
        '--platform', 'aws-p4d', '--models', '14b', '--schemes', 'concord', '--variants', 'sync',
        '--repeats', '1', '--gpus', '8', '--cpus-per-rank', '12',
        '--precision', 'fp16', '--global-batch', '16', '--micro-batch', '4', '--seq-length', '1024',
        '--train-iters', '5', '--warmup', '1', '--save-async-parity', '--master-port', '19600', *extra])


def preflight(config, cache):
    master = config['nodes'][0]['private_ip']
    def one(node):
        result = cluster.remote(config, node, [config['remote_python'],
            config['remote_repo'] + '/pre-tests/gpt2/aws_p4d/preflight.py', master],
            capture_output=True, timeout=120)
        (cache / f"preflight-node-{node['rank']}.json").write_bytes(result.stdout)
        print(f"node {node['rank']}: host preflight passed", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, config['nodes']))
    def probe(node):
        with (cache / f"nccl-efa-probe-node-{node['rank']}.log").open('wb') as log:
            cluster.remote(config, node, [config['remote_python'],
                config['remote_repo'] + '/pre-tests/gpt2/aws_p4d/probe_node.py', master,
                str(node['rank']), '19200'], stdout=log, stderr=log, timeout=240)
        text = (cache / f"nccl-efa-probe-node-{node['rank']}.log").read_text(encoding='utf-8', errors='replace')
        if text.count('AWS_EFA_NCCL_PROBE_OK') != 8 or 'NET/OFI' not in text:
            raise RuntimeError(f"node {node['rank']}: missing 8 successful NCCL/OFI workers")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(probe, config['nodes']))
    print('Four-node NCCL/EFA preflight passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'bootstrap', 'prepare', 'preflight', 'run'])
    parser.add_argument('--config', type=Path, default=CACHE / 'cluster.json')
    parser.add_argument('--run-id', default='aws-p4d-14b-save-parity-20261119-run01')
    parser.add_argument('--train-iters', type=int, default=5,
                        help='8 steps give 6 non-writing overlap windows (1 warmup + 5 steady), plus write cleanup')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Invalid run ID')
    if args.train_iters < 5:
        parser.error('Need at least five training steps')
    options = arguments(args.run_id, ('--train-iters', str(args.train_iters)))
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.config.exists():
        config = json.loads(args.config.read_text(encoding='utf-8'))
    elif args.action == 'plan':
        config = json.loads((HERE / 'cluster.template.json').read_text(encoding='utf-8'))
        config['nodes'] = [dict(rank=i, public_ip=f'PENDING_PUBLIC_IP_{i}',
                                private_ip=f'PENDING_PRIVATE_IP_{i}', instance_id='PENDING') for i in range(4)]
    else:
        raise RuntimeError('Discover the four launched capacity-block instances first (launch.py discover)')
    plan = cluster.build_plan(config, options)
    target = CACHE / 'experiment-plan.json'
    target.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    if args.action == 'plan':
        print(target)
        return
    if config.get('platform') != 'aws-p4d':
        raise RuntimeError('This launcher requires an AWS p4d config')
    if len(config['nodes']) != 4 or any(n['instance_id'] == 'PENDING' for n in config['nodes']):
        raise RuntimeError('Four real AWS instances are required')
    if args.action == 'bootstrap':
        def one(node):
            destination = '/tmp/tfm-aws-bootstrap.sh'
            cluster.sftp(config, node, [
                f'put "{(HERE / "bootstrap.sh").as_posix()}" "{destination}"',
                f'put "{(HERE / "rebuild_te_core.sh").as_posix()}" "/tmp/tfm-aws-rebuild-te-core.sh"',
                f'put "{(HERE / "install_apex.sh").as_posix()}" "/tmp/tfm-aws-install-apex.sh"'], CACHE, 'bootstrap')
            with (CACHE / f"bootstrap-node-{node['rank']}.log").open('wb') as output:
                cluster.remote(config, node, ['bash', destination], stdout=output, stderr=output, timeout=2400)
            print(f"node {node['rank']}: bootstrap completed", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, config['nodes']))
    elif args.action == 'prepare':
        cluster.prepare(config, CACHE, ('concord',))
    elif args.action == 'preflight':
        preflight(config, CACHE)
    else:
        preflight(config, CACHE)  # Never publish 14B timings after transport fallback.
        # Freeze before training: another preparation must not replace this
        # run's source archive while its logs are being collected.
        snapshot = CACHE / 'run-provenance' / args.run_id
        snapshot.mkdir(parents=True, exist_ok=False)
        for path in CACHE.iterdir():
            if path.name in ('source.tar.gz', 'source-manifest.json', 'experiment-plan.json',
                             'te-core-build.json', 'te-core-cuda128-build.log',
                             'desktop-alignment.json', 'aws-transport-audit.json',
                             'fabric_remote_smoke.cpp', 'test_remote_fabric.py') or path.name.startswith(('preflight-', 'nccl-efa-probe-', 'build-node-', 'te-core-node-', 'apex-build-node-', 'fabric-smoke-')):
                if path.is_file():
                    shutil.copy2(path, snapshot / path.name)
        cluster.run(config, options, CACHE, plan)
        directory = ROOT / 'logs/aws-a100' / args.run_id
        publish(directory)
        provenance = directory / 'provenance'
        provenance.mkdir()
        for path in snapshot.iterdir():
            shutil.copy2(path, provenance / path.name)
        print('P2 overlap report:', directory / 'PARITY_OVERLAP.md', flush=True)


if __name__ == '__main__':
    main()
