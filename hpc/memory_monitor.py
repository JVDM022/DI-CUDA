"""Sample Slurm cgroup RAM while running a command inside its srun step."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def read_memory(directory):
    directory = Path(directory)
    v2 = (directory/'memory.current').is_file()
    def number(name):
        try:
            value = (directory/name).read_text().strip()
            return int(value) if value != 'max' else None
        except (OSError,ValueError):
            return None
    current = number('memory.current' if v2 else 'memory.usage_in_bytes')
    limit = number('memory.max' if v2 else 'memory.limit_in_bytes')
    if limit is not None and limit >= 1 << 60:
        limit = None
    return dict(current_bytes=current, peak_bytes=number('memory.peak' if v2 else 'memory.max_usage_in_bytes'),
                limit_bytes=limit,source='cgroup-v2' if v2 else 'cgroup-v1')


def find_cgroup():
    # Honor mount roots: on some nodes the process sees a cgroup namespace.
    memberships = Path('/proc/self/cgroup').read_text().splitlines()
    for mount in Path('/proc/self/mountinfo').read_text().splitlines():
        left, _, right = mount.partition(' - ')
        fields, kind = left.split(), right.split()
        if not kind or kind[0] not in ('cgroup','cgroup2'):
            continue
        root, target = fields[3], Path(fields[4])
        for member in memberships:
            _, controllers, location = member.split(':',2)
            if kind[0]=='cgroup' and 'memory' not in controllers.split(','):
                continue
            if kind[0]=='cgroup2' and controllers:
                continue
            relative = os.path.relpath(location, root)
            if relative.startswith('..'):
                continue
            candidate = target/relative
            choices = []
            while candidate == target or target in candidate.parents:
                sample = read_memory(candidate)
                if sample['current_bytes'] is not None:
                    choices.append((candidate,sample['limit_bytes']))
                if candidate == target:
                    break
                candidate = candidate.parent
            bounded = [(p,limit) for p,limit in choices if limit is not None]
            if bounded:
                return min(bounded,key=lambda pair:pair[1])[0]
            if choices:
                return choices[0][0]
    return None


def write_sample(output, directory, previous_peak=0):
    sample = read_memory(directory) if directory else dict(current_bytes=None,peak_bytes=None,limit_bytes=None,source='unavailable')
    sample['peak_bytes'] = max(previous_peak,sample['peak_bytes'] or 0,sample['current_bytes'] or 0) or None
    sample['sampled_at'] = time.time()
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(sample))
    os.replace(temporary,output)
    return sample['peak_bytes'] or 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:
        parser.error('A command is required')
    try:
        directory = find_cgroup()
    except OSError:
        directory = None
    child = subprocess.Popen(command)
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda signum,frame:child.send_signal(signum))
    peak = 0
    def sample():
        nonlocal peak
        try:
            peak = write_sample(args.output,directory,peak)
        except OSError:
            pass  # Telemetry cannot make the scientific command fail.
    sample()
    while child.poll() is None:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sample()
    sample()
    raise SystemExit(child.returncode if child.returncode>=0 else 128-child.returncode)


if __name__ == '__main__':
    main()
