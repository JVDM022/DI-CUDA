"""Per-run Slurm submission journal. Runs on Kamiak, using only the standard library.

A pending submission is never replayed: an interrupted sbatch may have accepted
it. An operator must reconcile that case, rather than risk duplicate GPU jobs.
"""
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def command(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, timeout=40).strip()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL,errno.ENOTSUP):
                raise
    finally:
        os.close(descriptor)


class Controller:
    def __init__(self, folder, execute=command):
        self.folder = Path(folder).resolve()
        self.config = json.loads((self.folder/'memory_config.json').read_text())
        self.scratch = self.config.get('scratch_run') is True
        self.install = Path.home()/'kikuchipyCUDA' if self.scratch else self.folder.parents[1]
        self.output = self.folder if self.scratch else self.install
        self.workdir = self.folder if self.scratch else self.install/'dictionary-indexing-cuda'
        self.execute = execute
        self.validate()
        self.path = self.folder/'memory_state.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(jobs={}, history=[], pending=None, cancel=[], events=[])

    def validate(self):
        c = self.config
        if not isinstance(c.get('ids'), list) or len(c['ids']) not in (1, 2) or any(type(x) is not int or x < 0 for x in c['ids']) or len(set(c['ids'])) != len(c['ids']):
            raise ValueError('Invalid phase assignments')
        for key, low, high in [('memory_gb',16,512),('ceiling_gb',16,512),('retry_limit',0,2),('gpus',1,2),('hours',1,168)]:
            if type(c.get(key)) is not int or not low <= c[key] <= high:
                raise ValueError('Invalid '+key)
        if c['ceiling_gb'] < c['memory_gb']:
            raise ValueError('RAM request exceeds the approved ceiling')
        if type(c.get('npa')) is not bool or not isinstance(c.get('resolution'), (int,float)) or not math.isfinite(c['resolution']) or not .1 <= c['resolution'] <= 30:
            raise ValueError('Invalid indexing settings')

    def save(self):
        atomic_json(self.path, self.state)

    def event(self, text):
        self.state['events'].append(dict(time=time.time(), text=text))
        self.state['events'] = self.state['events'][-100:]

    def submit(self, key, args, info):
        if self.state['pending']:
            raise RuntimeError('Submission outcome uncertain; reconcile the pending submission before retrying.')
        args = ['--comment='+self.folder.name+'-'+key+'-'+str(len(self.state['events'])),*args]
        self.state['pending'] = dict(key=key, time=time.time(), args=args)
        self.save()  # Intent must reach disk before sbatch is executed.
        output = self.execute(['sbatch','--parsable', *args])
        job = output.split(';')[0]
        if not re.fullmatch(r'[0-9]+', job):
            raise RuntimeError('Unrecognized sbatch response; submission needs reconciliation')
        old = self.state['jobs'].get(key)
        if old:
            self.state['history'].append(old)
            if key == 'merge':
                self.state['cancel'].append(old['id'])
        self.state['jobs'][key] = dict(info, id=job)
        self.state['pending'] = None
        self.event(f"{info['role']}: accepted job {job}")
        self.save()

    def phase(self, index, memory, retries):
        c = self.config
        days, hours = divmod(c['hours'],24)
        time_limit = (f'{days}-' if days else '')+f'{hours:02d}:00:00'
        exports = '--export=ALL,KAMIAK_MEMORY_RUN='+str(self.folder)
        if self.scratch:
            exports += ',KAMIAK_DI_OUTPUT_ROOT='+str(self.folder)
        args = [exports,f'--gres=gpu:{c["gpus"]}',f'--mem={memory}G',f'--time={time_limit}',
                '--chdir='+str(self.workdir),
                str(self.folder/'submit_two_gpu.slurm'),'--patterns',str(self.folder/'scan.up1'),
                '--ang',str(self.folder/'scan.ang'),'--master',str(self.folder/f'master{index+1}.sht'),
                '--devices',str(c['gpus']),'--limit','0','--resolution',str(c['resolution'])]
        if c['npa']:
            args.append('--npa')
        self.submit(f'phase{index}',args,dict(role=f'Phase {c["ids"][index]}',index=index,memory_gb=memory,retries=retries))

    def merge(self):
        import shlex
        phases = [self.state['jobs'][f'phase{i}']['id'] for i in range(2)]
        if self.state['jobs'].get('merge',{}).get('inputs') == phases:
            return
        root = self.install
        args = [str(root/'KikuchiPyCUDA/bin/python'),str(self.folder/'merge_cobalt.py'),
                *[str(self.output/f'dictionary-run-{job}/indexed.h5') for job in phases],
                str(self.folder/'combined'),*[str(x) for x in self.config['ids']],
                str(self.folder/'master1.sht'),str(self.folder/'master2.sht')]
        self.submit('merge',['--partition=kamiak','--cpus-per-task=2','--mem=8G','--time=00:30:00',
                            '--job-name=phase-merge','--chdir='+str(self.workdir),
                            '--dependency=afterok:'+':'.join(phases),'--wrap='+shlex.join(args)],
                    dict(role='Merge',inputs=phases))

    def statuses(self):
        ids = [value['id'] for value in self.state['jobs'].values()]
        if not ids:
            return {}
        output = self.execute(['sacct','-n','-P','-j',','.join(ids),'--format=JobIDRaw,State%30,Elapsed,ExitCode'])
        result = {}
        for line in output.splitlines():
            fields = [field.strip() for field in line.split('|')]
            if len(fields)>=4 and fields[0] in ids:
                result[fields[0]] = fields[1:4]
        return result

    def step(self):
        if not self.path.exists() and not (self.folder/'memory_ready').is_file():
            raise RuntimeError('Upload has not been verified. No jobs were submitted.')
        if self.state['pending']:
            raise RuntimeError('A submission outcome is uncertain. Automatic submission is paused to prevent duplicate jobs.')
        for i in range(len(self.config['ids'])):
            if f'phase{i}' not in self.state['jobs']:
                self.phase(i,self.config['memory_gb'],0)
        statuses = self.statuses()
        for i in range(len(self.config['ids'])):
            info = self.state['jobs'][f'phase{i}']
            state = statuses.get(info['id'],[''])[0].split()[0]
            if state == 'OUT_OF_MEMORY':
                memory = min(info['memory_gb']*2,self.config['ceiling_gb'])
                if info['retries'] < self.config['retry_limit'] and memory > info['memory_gb']:
                    self.phase(i,memory,info['retries']+1)
        if len(self.config['ids']) == 2:
            self.merge()
        for job in list(self.state['cancel']):
            self.execute(['scancel',job])
            self.state['cancel'].remove(job)
            self.save()

    def snapshot(self, error=None):
        jobs = {info['id']:{k:v for k,v in info.items() if k!='id'} for info in self.state['jobs'].values()}
        memory = {}
        for info in self.state['jobs'].values():
            if 'index' in info:
                try:
                    memory[info['id']] = json.loads((self.folder/f'memory-{info["id"]}.json').read_text())
                except (OSError,ValueError):
                    pass
        missing = [info['id'] for info in self.state['jobs'].values() if 'index' in info and memory.get(info['id'],{}).get('current_bytes') is None]
        if missing:
            try:
                output = self.execute(['sacct','-n','-P','-j',','.join(missing),'--format=JobIDRaw,MaxRSS'])
                for line in output.splitlines():
                    fields = [field.strip() for field in line.split('|')]
                    if len(fields)<2:
                        continue
                    job = fields[0].split('.')[0]
                    match = re.fullmatch(r'([0-9.]+)([KMGT]?)',fields[1].strip())
                    if job in missing and match:
                        value = int(float(match[1])*1024**(' KMGT'.index(match[2]) if match[2] else 0))
                        sample = memory.setdefault(job,dict(source='slurm-accounting',current_bytes=None,sampled_at=time.time()))
                        sample['task_peak_bytes'] = max(value,sample.get('task_peak_bytes',0))
            except Exception:
                pass  # Accounting is optional; a missing sample is not zero RAM.
        return dict(jobs=jobs,history=self.state['history'],events=self.state['events'],memory=memory,
                    pending=self.state['pending'],error=error,complete=all(f'phase{i}' in self.state['jobs'] for i in range(len(self.config['ids']))) and (len(self.config['ids'])==1 or 'merge' in self.state['jobs']))


def main():
    folder = Path(__file__).resolve().parent
    # Both refreshes and initial submission use the same lock and durable journal.
    with (folder/'memory.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        control = Controller(folder)
        error = None
        try:
            control.step()
        except Exception as exc:
            error = str(exc)
        print(json.dumps(control.snapshot(error)),flush=True)


if __name__ == '__main__':
    main()
