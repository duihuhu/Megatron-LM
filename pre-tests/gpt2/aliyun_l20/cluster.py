"""Prepare and run the four-host EC experiment matrix using OpenSSH SFTP/SSH."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import ipaddress
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import time

from report import summarize
from run_index import write_index
from runtime_platform import log_root
from benchmark_config import (MODELS, SCHEMES, EC_SCHEMES, LOG_ROOT,
                              add_training_arguments, experiment_cases, model_config,
                              node_arguments, validate_vocabulary)

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def ssh_options(config):
    known = Path(config['known_hosts'])
    if not known.is_absolute():
        known = ROOT / known
    known.parent.mkdir(parents=True, exist_ok=True)
    return ['-p', str(config['port']), '-i', str(Path(config['identity_file']).expanduser()),
            '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ClearAllForwardings=yes',
            '-o', 'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=accept-new',
            '-o', 'UserKnownHostsFile=' + known.as_posix()]


def remote(config, node, argv, **kwargs):
    return subprocess.run(['ssh', *ssh_options(config),
                           f"{config['user']}@{node['public_ip']}", shlex.join(remote_argv(config, argv))], check=True, **kwargs)


def remote_argv(config, argv):
    values = config.get('remote_env', {})
    return ['env', *(key + '=' + value for key, value in values.items()), *argv] if values else argv


def sftp(config, node, lines, cache, label):
    batch = cache / f"{label}-node-{node['rank']}.sftp"
    batch.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    options = ssh_options(config)
    options[0] = '-P'  # sftp uses -P for the port.
    return subprocess.run(['sftp', '-q', *options, '-b', str(batch),
                           f"{config['user']}@{node['public_ip']}"], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def pack_source(cache):
    command = ['git', '-c', f'safe.directory={ROOT.as_posix()}',
               'ls-files', '--cached', '--others', '--exclude-standard', '-z']
    names = subprocess.check_output(command, cwd=ROOT).decode('utf-8').split('\0')
    excluded = {'.git', '.vscode', '.idea', '.codex', '.aws', '.aliyun', 'local', 'logs', 'tmp',
                'node_modules', '__pycache__', '.venv', 'venv', 'docs', 'images', 'build', 'dist'}
    binaries = {'.so', '.pyd', '.dll', '.exe', '.o', '.a', '.lib', '.pt', '.pth', '.ckpt',
                '.bin', '.idx', '.safetensors', '.pem', '.key', '.pyc', '.log'}
    manifest = {}
    archive_path = cache / 'source.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        for name in sorted(set(filter(None, names))):
            relative = PurePosixPath(name)
            path = ROOT / name
            if (any(part in excluded for part in relative.parts) or path.is_symlink()
                    or not path.is_file() or path.suffix in binaries or path.name.startswith('.env')):
                continue
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            archive.add(path, arcname=name)
        manifest_path = cache / 'source-manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        archive.add(manifest_path, arcname='benchmark-source-manifest.json')
    return archive_path, manifest


INSTALL = r'''
import hashlib,json,sys,tarfile
from pathlib import Path
repo,source=Path(sys.argv[1]),Path(sys.argv[2])
marker=repo/'.tfm-gemini-benchmark'
if repo.exists() and not marker.is_file():
    raise RuntimeError('Refusing to overwrite an unmanaged repository: '+str(repo))
repo.mkdir(parents=True,exist_ok=True)
with tarfile.open(source) as archive:
    for member in archive.getmembers():
        destination=(repo/member.name).resolve()
        if not member.isfile() or not destination.is_relative_to(repo.resolve()):
            raise RuntimeError('Unsafe archive entry: '+member.name)
    archive.extractall(repo)
manifest=json.loads((repo/'benchmark-source-manifest.json').read_text())
for name,digest in manifest.items():
    if hashlib.sha256((repo/name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Source hash mismatch: '+name)
marker.write_text('Managed Gemini performance workspace\n')
print(json.dumps({'verified_files':len(manifest),'repo':str(repo)}))
'''


def prepare(config, cache, schemes=EC_SCHEMES):
    archive, manifest = pack_source(cache)
    destination = '/tmp/tfm-gemini-l20-source.tar.gz'
    print(f'SFTP source snapshot: {len(manifest)} files, {archive.stat().st_size / 1024**2:.1f} MiB', flush=True)

    def one(node):
        sftp(config, node, [f'put "{archive.as_posix()}" "{destination}"'], cache, 'upload')
        install = remote(config, node, ['python3', '-c', INSTALL, config['remote_repo'], destination],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(f"node {node['rank']}: {install.stdout.strip()}", flush=True)
        repo = config['remote_repo']
        builders = {'basic_ec': 'python3 setup_simple_basic_ec.py build_ext --inplace',
                    'eccheck': 'python3 setup_simple.py build_ext --inplace',
                    'concord': 'python3 setup_simple_concord.py build_ext --inplace',
                    'gemini': 'bash build_gemini_replicas.sh'}
        fabric = '1' if config.get('platform') == 'aws-p4d' else '0'
        dataset = 'make -C ' + shlex.quote(repo + '/megatron/core/datasets')
        if fabric == '1':
            # A DLAMI venv can have a different Python ABI from /usr/bin/python3-config.
            dataset = 'python3 -c ' + shlex.quote(
                'import subprocess,sysconfig; subprocess.check_call(["make","-C",'
                + repr(repo + '/megatron/core/datasets') + ',"LIBEXT="+sysconfig.get_config_var("EXT_SUFFIX")])')
        build = ['bash', '-c' if fabric == '1' else '-lc', dataset
                 + ' && cd ' + shlex.quote(repo + '/megatron/core/dist_checkpointing/strategies')
                 + ''.join(' && CKPT_WITH_LIBFABRIC=' + fabric + ' ' + builders[scheme] for scheme in schemes)]
        with (cache / f"build-node-{node['rank']}.log").open('w') as log:
            remote(config, node, build, stdout=log, stderr=subprocess.STDOUT)
        print(f"node {node['rank']}: {', '.join(schemes)} native builds completed", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(one, node) for node in config['nodes']]):
            future.result()


def build_plan(config, args):
    validate_vocabulary(ROOT / 'pre-tests/gpt2/data/gpt2-vocab.json', args.vocab_size)
    cases = list(experiment_cases(args))
    if not cases:
        raise ValueError('No experiment cases selected')
    if args.master_port < 1024 or args.master_port + (len(cases) - 1) * 100 + 8000 > 65535:
        raise ValueError('Master/checkpoint port range is outside 1024..65535')
    def command(case, node, port):
        argv = node_arguments(args, case, node, config['nodes'][0]['private_ip'], port, config['remote_repo'])
        argv[0] = config.get('remote_python', argv[0])
        return remote_argv(config, argv)
    return {'run_id': args.run_id, 'cluster': config,
            'cpu_budget_logical_per_node': args.cpus_per_rank * args.gpus,
            'isolated_recovery_cpu': args.isolated_recovery_cpu,
            'model_configurations': {model: model_config(args, model) for model in args.models},
            'cases': [{**case.record(), 'nodes': [command(case, node, args.master_port + index * 100)
                                                for node in config['nodes']]}
                      for index, case in enumerate(cases)]}


def run(config, args, cache, plan):
    logs = log_root(args.platform)
    run_directory = ROOT / logs / args.run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / 'configuration.json').write_text(json.dumps({
        'cluster': config, 'arguments': vars(args), 'plan': plan, 'checkpoint_location': '/dev/shm (tmpfs)',
        'transport': ('EFA/libfabric host checkpoint buffers; NCCL AWS OFI plugin with GPUDirect'
                      if args.platform == 'aws-p4d' else 'verbs/eRDMA, checkpoint host buffers; NCCL GPU Direct disabled uniformly'),
    }, indent=2, default=str) + '\n')
    status = {'status': 'starting', 'run_id': args.run_id, 'phases': {}}

    def update(value):
        status['status'] = value
        status['updated_at'] = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
        path = run_directory / 'status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(path)
        write_index(run_directory, plan, status, publish_root=True)
        print(status['updated_at'], value, flush=True)

    for case in plan['cases']:
        label = case['relative_path']
        phase = run_directory / label
        phase.mkdir(parents=True)
        commands, processes, streams = [], [], []
        status['phases'][label] = {'status': 'running'}
        update('running_' + label)
        last_index = time.monotonic()
        try:
            for node, argv in zip(config['nodes'], case['nodes']):
                command = ['ssh', *ssh_options(config), f"{config['user']}@{node['public_ip']}", shlex.join(argv)]
                commands.append(command)
                log = (phase / f"node-{node['rank']}-ssh.log").open('w')
                streams.append(log)
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            (phase / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
            deadline = time.monotonic() + args.timeout
            while True:
                codes = [process.poll() for process in processes]
                failures = [(rank, code) for rank, code in enumerate(codes) if code not in (None, 0)]
                if failures:
                    raise RuntimeError(f'{label}: node failures {failures}; inspect {phase}')
                if all(code == 0 for code in codes):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f'{label} exceeded {args.timeout}s')
                if time.monotonic() - last_index >= 10:
                    write_index(run_directory, plan, status, publish_root=True)
                    last_index = time.monotonic()
                time.sleep(1)
            status['phases'][label]['status'] = 'collecting'
            update('collecting_' + label)
        except BaseException:
            status['phases'][label]['status'] = 'failed'
            update('failed_' + label)
            # Signal only this new benchmark run, never arbitrary GPU processes.
            for node in config['nodes']:
                stop_file = f"{config['remote_repo']}/{logs}/{args.run_id}/{label}/node-{node['rank']}/STOP"
                try:
                    remote(config, node, ['touch', stop_file], timeout=20,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except (subprocess.SubprocessError, OSError):
                    pass
            for process in processes:
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.terminate()
            raise
        finally:
            for stream in streams:
                stream.close()
            for node in config['nodes']:
                source = f"{config['remote_repo']}/{logs}/{args.run_id}/{label}/node-{node['rank']}"
                try:
                    sftp(config, node, [f'get -r "{source}" "{phase.as_posix()}/"'], cache, 'download-case')
                except subprocess.CalledProcessError as error:
                    print(f"node {node['rank']}: log download failed: {error.stderr[-500:]}", flush=True)
        try:
            group = phase.parent
            details = summarize(group, args.warmup, args.train_iters, args.global_batch, args.seq_length, args.gpus * 4)
            (phase / 'summary.json').write_text(json.dumps(details, indent=2) + '\n')
            status['phases'][label]['status'] = 'completed'
            update('completed_' + label)
        except BaseException:
            status['phases'][label]['status'] = 'failed_validation'
            update('failed_validation_' + label)
            raise
    result = {'model_configurations': plan['model_configurations'], 'results': {}}
    for case in plan['cases']:
        group = '/'.join(case['relative_path'].split('/')[:-1])
        if group not in result['results']:
            result['results'][group] = summarize(run_directory / group, args.warmup, args.train_iters,
                                                args.global_batch, args.seq_length, args.gpus * 4)
    for group, summary in result['results'].items():
        baseline = result['results'].get(group.rsplit('/', 1)[0] + '/baseline', {})
        reference = baseline.get('variants', {}).get('baseline', {}).get('host_memory', {}).get('nodes', {})
        if reference:
            for variant, values in summary['variants'].items():
                if variant == 'baseline':
                    continue
                nodes = values['host_memory']['nodes']
                values['host_memory']['extra_peak_vs_baseline_bytes_by_node'] = {
                    node: entry['peak_before_write_bytes'] - reference[node]['peak_before_write_bytes']
                    for node, entry in nodes.items()}
    (run_directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    update('completed')
    print(f"Completed {len(plan['cases'])} cases. Summary: {run_directory / 'summary.json'}", flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--config', type=Path, default=HERE / 'cluster.json')
    parser.add_argument('--run-id', default=datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--models', nargs='+', type=str.lower, choices=MODELS, default=['10b', '14b', '20b'])
    parser.add_argument('--schemes', nargs='+', choices=SCHEMES, default=list(EC_SCHEMES))
    parser.add_argument('--variants', nargs='+', choices=['baseline', 'sync', 'async'], default=['baseline', 'sync'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--skip-combinations', nargs='*', default=[], metavar='MODEL:SCHEME')
    parser.add_argument('--dry-run', action='store_true', help='Print the run plan without SSH, uploads, or GPU jobs')
    parser.add_argument('--plan-file', type=Path, help='Write the exact reviewable run plan as JSON')
    parser.add_argument('--train-iters', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--gpus', type=int, choices=[1, 2, 4, 8],
                        help='GPUs per host (default: cluster.json gpus_per_node)')
    add_training_arguments(parser)
    parser.add_argument('--master-port', type=int, default=16800)
    parser.add_argument('--timeout', type=int, default=1800)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Invalid run ID')
    if args.repeats < 1:
        parser.error('Repeat count must be positive')
    if not math.isfinite(args.memory_sample_interval) or args.memory_sample_interval < .05:
        parser.error('Memory sample interval must be at least 0.05 seconds')
    if args.profile_process_cpu and not args.cpu_bind:
        parser.error('--profile-process-cpu requires --cpu-bind for disjoint CPU normalization')
    if args.isolated_recovery_cpu and (not args.save_hw or not args.profile_process_cpu or args.variants != ['sync']):
        parser.error('--isolated-recovery-cpu requires --save-hw --profile-process-cpu --variants sync')
    for name in ('models', 'schemes', 'variants'):
        if len(getattr(args, name)) != len(set(getattr(args, name))):
            parser.error('Duplicate entries in --' + name)
    if args.warmup < 1 or args.train_iters < args.warmup + 3:
        parser.error('Need warmup iterations, at least one measured iteration, and two excluded write-tail iterations')
    config = json.loads(args.config.read_text())
    if args.gpus is None:
        args.gpus = config['gpus_per_node']
    if args.gpus not in (1, 2, 4, 8) or args.gpus > config.get('available_gpus_per_node', config['gpus_per_node']):
        parser.error('Requested GPU count exceeds the configured host capacity')
    if len(config['nodes']) != 4 or [n['rank'] for n in config['nodes']] != list(range(4)):
        parser.error('Expected four ordered nodes')
    for node in config['nodes']:
        ipaddress.ip_address(node['public_ip'])
        ipaddress.ip_address(node['private_ip'])
    try:
        plan = build_plan(config, args)
    except ValueError as error:
        parser.error(str(error))
    if args.plan_file:
        args.plan_file.parent.mkdir(parents=True, exist_ok=True)
        args.plan_file.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    if args.dry_run:
        if args.plan_file:
            print(f"Prepared {len(plan['cases'])} cases: {args.plan_file}")
        else:
            print(json.dumps(plan, indent=2))
        return
    cache = ROOT / config.get('local_cache', 'local/aliyun-l20-20261117')
    cache.mkdir(parents=True, exist_ok=True)
    if args.action == 'prepare':
        prepare(config, cache, args.schemes)
    else:
        run(config, args, cache, plan)


if __name__ == '__main__':
    main()
