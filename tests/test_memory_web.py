import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('managed_web',Path(__file__).parents[1]/'desktop/kamiak_web.py')
web=importlib.util.module_from_spec(spec);spec.loader.exec_module(web)


class ManagedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        (self.folder/'scan.ang').write_text('# Phase 1\n# MaterialName Alpha\n# GRID: SqrGrid\n0 0 0 0 0 0 0 1\n')
        (self.folder/'scan.up1').write_bytes(struct.pack('<4i',1,4,4,16)+bytes(16))
        (self.folder/'master.sht').write_bytes(b'master')
        self.data=dict(user='researcher',ang=str(self.folder/'scan.ang'),up=str(self.folder/'scan.up1'),masters=[str(self.folder/'master.sht')],ids=[1],resolution=1,gpus=2,hours=3,npa=True,managed_memory=True,auto_memory=True,memory_ceiling_gb=256,memory_retries=1)

    def test_estimate_and_policy_are_reviewed_before_submission(self):
        session=web.Session()
        settings=session.selection(self.data)[5]
        self.assertEqual(settings['memory_gb'],session.state['memory_estimate']['recommended_gb'])
        self.assertEqual(settings['memory_policy'],dict(ceiling_gb=256,retry_limit=1))
        self.assertEqual(session.state['memory_estimate']['patterns'],1)
        with self.assertRaisesRegex(ValueError,'ceiling'):
            session.selection(dict(self.data,memory_ceiling_gb=16))
        with self.assertRaisesRegex(ValueError,'retries'):
            session.selection(dict(self.data,memory_retries=3))

    def test_saved_run_survives_restart_without_manual_export(self):
        record = dict(schema=2, user='researcher', folder='kikuchipyCUDA/scans/di-abcdef123456',
                      jobs={'123':dict(role='Phase 1')}, complete=True)
        with patch.object(web.Path,'home',return_value=self.folder):
            first=web.Session()
            first.state['run']=record
            first.persist_run()
            reopened=web.Session()
            saved=reopened.state['saved_runs']
            self.assertEqual([item['id'] for item in saved],['di-abcdef123456'])
            reopened.perform('open_saved',dict(id=saved[0]['id']))
            self.assertEqual(reopened.state['run'],record)
            self.assertEqual(reopened.state['statuses'],{})

    def test_manual_memory_is_respected_and_no_retry_is_supported(self):
        settings=web.Session().selection(dict(self.data,auto_memory=False,memory_gb=192,memory_retries=0))[5]
        self.assertEqual(settings['memory_gb'],192)
        self.assertEqual(settings['memory_policy']['retry_limit'],0)

    def test_scan_size_and_worker_count_change_the_estimate_without_reading_patterns(self):
        path=self.folder/'large.up1'
        path.write_bytes(struct.pack('<4i',1,120,120,16))
        from types import SimpleNamespace
        # Stub only the file size; never allocate a multi-GB fixture on Windows.
        with patch.object(Path,'stat',return_value=SimpleNamespace(st_size=16+1005615*120*120)):
            one=web.estimate_memory(path,1,False,1)
            two=web.estimate_memory(path,2,True,1)
        self.assertGreater(two['recommended_gb'],one['recommended_gb'])
        self.assertEqual(two['patterns'],1005615)
        self.assertGreater(two['recommended_gb'],64)

    def test_submit_passes_reviewed_policy_and_saves_receipt_without_credentials(self):
        session=web.Session();session.state['connected_user']='researcher'
        def submit(user,files,ids,npa,log,**settings):
            self.assertEqual(settings['memory_policy'],dict(ceiling_gb=256,retry_limit=1))
            log('Run folder: ~/kikuchipyCUDA/scans/di-123456abcdef')
            log('Phase 1 job: 123')
        with patch.object(web,'submit',side_effect=submit),patch.object(web.Path,'home',return_value=self.folder):
            session.perform('submit',self.data)
        saved=json.loads(Path(session.state['receipt_path']).read_text())
        self.assertTrue(saved['complete'])
        self.assertTrue(saved['managed_memory'])
        self.assertEqual(saved['jobs'],{'123':{'role':'Phase 1'}})
        self.assertNotIn('token',saved)

    def test_refresh_replaces_ids_before_status_and_download_checks(self):
        session=web.Session()
        session.state['run']=dict(schema=2,user='researcher',folder='kikuchipyCUDA/scans/di-123456abcdef',managed_memory=True,complete=True,jobs={'123':dict(role='Phase 1')})
        result=dict(jobs={'456':dict(role='Phase 1',memory_gb=256,retries=1)},complete=True,history=[dict(id='123',role='Phase 1')],events=[],memory={'456':dict(current_bytes=20,peak_bytes=30,limit_bytes=40)},error=None)
        with patch.object(web,'memory_snapshot',return_value=result),patch.object(web,'job_status',return_value={'456':['RUNNING','','0:0']}) as statuses,patch.object(web,'job_progress',return_value={}),patch.object(web.Path,'home',return_value=self.folder):
            session.perform('refresh',{})
        self.assertEqual(list(statuses.call_args.args[1]),['456'])
        self.assertEqual(session.state['memory']['456']['current_bytes'],20)
        saved=json.loads(Path(session.state['receipt_path']).read_text())
        self.assertEqual(list(saved['jobs']),['456'])
        self.assertEqual(saved['history'][0]['id'],'123')

    def test_partial_receipt_can_resume_and_uncertainty_is_visible(self):
        receipt=dict(schema=2,user='researcher',folder='kikuchipyCUDA/scans/di-123456abcdef',managed_memory=True,complete=False,jobs={})
        session=web.Session();session.perform('restore',dict(receipt=receipt))
        result=dict(jobs={},complete=False,history=[],events=[],memory={},error='Submission outcome uncertain')
        with patch.object(web,'memory_snapshot',return_value=result),patch.object(web,'job_progress',return_value={}),patch.object(web.Path,'home',return_value=self.folder):
            session.perform('refresh',{})
        self.assertEqual(session.state['run']['recovery_error'],'Submission outcome uncertain')
        self.assertEqual(session.state['statuses'],{})
