"""Start the ordinary install_serve service and run the full non-thinking benchmark."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from tools.phase import atomic_json, cleanup_group

ROOT = Path(__file__).resolve().parents[1]


def wait_ready(proc, port, timeout):
    deadline = time.monotonic() + timeout
    next_update = 0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'installer/service exited before readiness: {proc.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        if time.monotonic() >= next_update:
            print(f'[oscar] waiting for owned service on port {port}', flush=True)
            next_update = time.monotonic() + 30
        time.sleep(1)
    raise TimeoutError('service startup deadline exceeded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-dir', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/target.json')
    parser.add_argument('--rear-cards', action='store_true')
    parser.add_argument('--max-out-len', type=int, default=4096)
    parser.add_argument('--startup-timeout', type=int, default=7200)
    args = parser.parse_args()
    if args.max_out_len < 1 or args.startup_timeout < 1:
        parser.error("output limit and startup timeout must be positive")
    shared = args.shared_dir.resolve(strict=True)
    model = args.model_config.resolve(strict=True)
    config = args.config.resolve(strict=True)
    port = 7878 if args.rear_cards else int(json.loads(config.read_text())['port'])
    # Never attach to or terminate an independently running service.
    with socket.socket() as probe:
        probe.bind(('0.0.0.0', port))
    output = shared / ('oscar-managed-benchmark-' + time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8])
    output.mkdir()
    report = dict(status='starting', port=port, resource='CPU+NPU', containers=1, output=str(output))
    service = client = None
    threads = []
    def start(command, name):
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))
        def pump():
            with (output / (name + '.log')).open('wb') as log:
                for chunk in iter(lambda: proc.stdout.read1(65536), b''):
                    log.write(chunk); log.flush()
                    sys.stdout.write(chunk.decode('utf-8', errors='replace')); sys.stdout.flush()
        thread = threading.Thread(target=pump, daemon=True); thread.start(); threads.append(thread)
        return proc
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        command = ['bash', 'scripts/install_serve.sh', '--variant', 'candidate', '--config', str(config), '--log-dir', str(output / 'service')]
        if args.rear_cards:
            command.append('--rear-cards')
        report['service_command'] = command
        atomic_json(output / 'report.json', report)
        service = start(command, 'service-console')
        wait_ready(service, port, args.startup_timeout)
        report['status'] = 'benchmarking'
        effective = output / 'service/effective-target.json'
        if effective.exists():
            report['effective_service_config'] = json.loads(effective.read_text())
        atomic_json(output / 'report.json', report)
        client = start(['bash', 'scripts/rerun_longbenchv2.sh', '--shared-dir', str(shared),
            '--model-config', str(model), '--max-out-len', str(args.max_out_len), '--disable-thinking',
            '--service-endpoint-port', str(port)], 'benchmark-console')
        while client.poll() is None:
            if service.poll() is not None:
                raise RuntimeError('owned service exited during benchmark')
            time.sleep(1)
        report.update(status='completed' if client.returncode == 0 else 'failed', benchmark_returncode=client.returncode)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        print(report['error'], file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        cleanup = {}
        for name, proc in [('client', client), ('service', service)]:
            if proc is not None:
                cleanup[name] = cleanup_group(proc, grace=60)
        for thread in threads:
            thread.join(timeout=5)
        report['cleanup'] = cleanup
        if not all(cleanup.values()):
            report['status'] = 'failed'
        atomic_json(output / 'report.json', report)
        print('MANAGED_BENCHMARK_DONE ' + json.dumps({k:v for k,v in report.items() if k != 'effective_service_config'}), flush=True)
    return 0 if report['status'] == 'completed' else 1

if __name__ == '__main__':
    raise SystemExit(main())
