"""Exercise recovery against a fake Slurm; never submit real cluster jobs."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name,Path(__file__).parents[1]/path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

control = module('memory_control','desktop/memory_control.py')
monitor = module('memory_monitor','hpc/memory_monitor.py')


class Slurm:
    def __init__(self):
        self.submissions = []
        self.states = {}
        self.cancelled = []
        self.uncertain = False
        self.cancel_error = False

    def __call__(self,args):
        if args[0]=='sbatch':
            job = str(100+len(self.submissions))
            self.submissions.append(args)
            self.states[job] = ['PENDING','00:00','0:0']
            if self.uncertain:
                raise subprocess.TimeoutExpired(args,40)
            return job+';cluster'
        if args[0]=='sacct':
            ids = args[args.index('-j')+1].split(',')
            if args[-1]=='--format=JobIDRaw,MaxRSS':
                return '\n'.join(f'{job}.0|1024K|' for job in ids)
            return '\n'.join('|'.join([job,*self.states[job]]) for job in ids if job in self.states)
        if args[0]=='scancel':
            if self.cancel_error:
                raise RuntimeError('Cannot cancel old merge')
            self.cancelled.append(args[1])
            return ''
        raise AssertionError(args)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)/'kikuchipyCUDA/scans/di-123456abcdef'
        self.folder.mkdir(parents=True)
        self.config = dict(ids=[1,3],memory_gb=128,ceiling_gb=256,retry_limit=1,gpus=2,hours=3,resolution=1,npa=True)
        self.slurm = Slurm()
        self.save_config()
        (self.folder/'memory_ready').touch()

    def save_config(self):
        (self.folder/'memory_config.json').write_text(json.dumps(self.config))

    def controller(self):
        return control.Controller(self.folder,self.slurm)

    def test_unverified_upload_cannot_trigger_initial_submission(self):
        (self.folder/'memory_ready').unlink()
        with self.assertRaisesRegex(RuntimeError,'not been verified'):self.controller().step()
        self.assertEqual(self.slurm.submissions,[])

    def test_first_submission_and_refresh_are_idempotent(self):
        c = self.controller();c.step();c.step()
        self.assertEqual(len(self.slurm.submissions),3)
        self.assertTrue(c.snapshot()['complete'])
        self.assertIn('--mem=128G',self.slurm.submissions[0])
        self.assertIn('--export=ALL,KAMIAK_MEMORY_RUN='+str(self.folder),self.slurm.submissions[0])
        self.assertIn('--dependency=afterok:100:101',self.slurm.submissions[2])

    def test_oom_replaces_only_failed_phase_and_updates_both_merge_inputs_and_dependencies(self):
        c=self.controller();c.step()
        self.slurm.states['100']=['OUT_OF_MEMORY','00:10','0:125']
        self.slurm.states['101']=['COMPLETED','00:09','0:0']
        c.step();self.controller().step()
        self.assertEqual(len(self.slurm.submissions),5)
        self.assertIn('--mem=256G',self.slurm.submissions[3])
        self.assertIn('--dependency=afterok:103:101',self.slurm.submissions[4])
        wrap = next(arg for arg in self.slurm.submissions[4] if arg.startswith('--wrap='))
        self.assertIn('dictionary-run-103/indexed.h5',wrap)
        self.assertIn('dictionary-run-101/indexed.h5',wrap)
        self.assertNotIn('dictionary-run-100/',wrap)
        self.assertEqual(self.slurm.cancelled,['102'])
        self.assertEqual(c.state['jobs']['phase1']['id'],'101')
        self.assertEqual(len(c.state['history']),2)

    def test_retry_limit_and_ceiling_prevent_further_submissions(self):
        c=self.controller();c.step()
        self.slurm.states['100']=['OUT_OF_MEMORY','','0:125'];c.step()
        self.slurm.states['103']=['OUT_OF_MEMORY','','0:125'];c.step();c.step()
        self.assertEqual(len(self.slurm.submissions),5)
        self.assertEqual(c.state['jobs']['phase0']['retries'],1)

    def test_non_oom_failure_never_triggers_memory_retry(self):
        c=self.controller();c.step()
        for state in ['FAILED','CANCELLED','TIMEOUT','PREEMPTED']:
            self.slurm.states['100']=[state,'','1:0'];c.step()
        self.assertEqual(len(self.slurm.submissions),3)

    def test_uncertain_submission_is_not_repeated_after_restart(self):
        self.slurm.uncertain=True
        with self.assertRaises(subprocess.TimeoutExpired):self.controller().step()
        resumed=self.controller()
        self.assertIsNotNone(resumed.state['pending'])
        with self.assertRaisesRegex(RuntimeError,'uncertain'):resumed.step()
        self.assertEqual(len(self.slurm.submissions),1)

    def test_resume_after_phase_acceptance_repairs_missing_merge_once(self):
        c=self.controller();c.phase(0,128,0);c.phase(1,128,0)
        resumed=self.controller();resumed.step();resumed.step()
        self.assertEqual(len(self.slurm.submissions),3)

    def test_cancel_failure_does_not_duplicate_replacement_jobs(self):
        c=self.controller();c.step()
        self.slurm.states['100']=['OUT_OF_MEMORY','','0:125']
        self.slurm.cancel_error=True
        for _ in range(2):
            with self.assertRaises(RuntimeError):self.controller().step()
        self.assertEqual(len(self.slurm.submissions),5)
        self.slurm.cancel_error=False;self.controller().step()
        self.assertEqual(self.slurm.cancelled,['102'])

    def test_both_phases_can_retry_and_merge_uses_both_replacements(self):
        c=self.controller();c.step()
        for job in ['100','101']:self.slurm.states[job]=['OUT_OF_MEMORY','','0:125']
        c.step()
        self.assertEqual(len(self.slurm.submissions),6)
        self.assertIn('--dependency=afterok:103:104',self.slurm.submissions[5])

    def test_ceilings_and_retry_configuration_are_validated(self):
        for change in [dict(ceiling_gb=64),dict(retry_limit=3),dict(gpus=3),dict(ids=[1,1]),dict(memory_gb='128'),dict(resolution=float('nan'))]:
            config=dict(self.config,**change)
            (self.folder/'memory_config.json').write_text(json.dumps(config))
            with self.assertRaises(ValueError):self.controller()

    def test_telemetry_and_accounting_fallback_are_distinguished(self):
        c=self.controller();c.step()
        (self.folder/'memory-100.json').write_text(json.dumps(dict(current_bytes=100,peak_bytes=200,limit_bytes=1000,source='cgroup-v2',sampled_at=123)))
        snap=c.snapshot()
        self.assertEqual(snap['memory']['100']['current_bytes'],100)
        self.assertEqual(snap['memory']['101']['task_peak_bytes'],1024**2)
        self.assertIsNone(snap['memory']['101']['current_bytes'])

    def test_single_phase_has_no_merge_and_zero_retries_are_respected(self):
        self.config.update(ids=[3],retry_limit=0);self.save_config()
        c=self.controller();c.step()
        self.slurm.states['100']=['OUT_OF_MEMORY','','0:125'];c.step()
        self.assertEqual(len(self.slurm.submissions),1)
        self.assertTrue(c.snapshot()['complete'])


class MonitorTests(unittest.TestCase):
    def test_v2_samples_and_retains_the_peak(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            for name,value in [('memory.current','50'),('memory.peak','100'),('memory.max','200')]:
                (directory/name).write_text(value)
            output=directory/'sample.json'
            monitor.write_sample(output,directory,150)
            sample=json.loads(output.read_text())
            self.assertEqual(sample['peak_bytes'],150)
            self.assertEqual(sample['limit_bytes'],200)
            self.assertEqual(sample['current_bytes'],50)

    def test_v1_and_unavailable_are_not_reported_as_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            (directory/'memory.usage_in_bytes').write_text('30')
            (directory/'memory.limit_in_bytes').write_text(str(1<<62))
            sample=monitor.read_memory(directory)
            self.assertEqual(sample['source'],'cgroup-v1')
            self.assertEqual(sample['current_bytes'],30)
            self.assertIsNone(sample['limit_bytes'])
            monitor.write_sample(directory/'missing.json',None)
            self.assertIsNone(json.loads((directory/'missing.json').read_text())['current_bytes'])

    def test_discovery_uses_the_limiting_parent_cgroup(self):
        with tempfile.TemporaryDirectory() as temp:
            mount=Path(temp)/'cg';leaf=mount/'job/step'
            leaf.mkdir(parents=True)
            for directory,limit in [(mount,'max'),(mount/'job','1000'),(leaf,'max')]:
                (directory/'memory.current').write_text('20')
                (directory/'memory.max').write_text(limit)
            original=Path.read_text
            def read(path,*args,**kwargs):
                if str(path)=='/proc/self/cgroup':return '0::/job/step\n'
                if str(path)=='/proc/self/mountinfo':return f'1 0 0:1 / {mount} rw - cgroup2 cgroup rw\n'
                return original(path,*args,**kwargs)
            with patch.object(Path,'read_text',read):
                self.assertEqual(monitor.find_cgroup(),mount/'job')

    def test_wrapper_preserves_command_exit_status_and_writes_a_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            import sys
            output=Path(temp)/'usage.json'
            result=subprocess.run([sys.executable,monitor.__file__,'--output',str(output),'--',sys.executable,'-c','raise SystemExit(7)'],capture_output=True,timeout=10)
            self.assertEqual(result.returncode,7)
            self.assertIn('sampled_at',json.loads(output.read_text()))
