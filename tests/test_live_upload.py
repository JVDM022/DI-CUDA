import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('live_web',Path(__file__).parents[1]/'desktop/kamiak_web.py')
web=importlib.util.module_from_spec(spec);spec.loader.exec_module(web)
import kamiak_di as backend
import upload_transfer


class UploadTests(unittest.TestCase):
    def test_streamed_bytes_match_the_actual_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source.up1';target=Path(temp)/'target.up1'
            source.write_bytes(bytes(range(256))*10000)
            events=[];popen=subprocess.Popen
            def local_process(*args,**kwargs):
                return popen([sys.executable,'-c','import sys;open(sys.argv[1],"wb").write(sys.stdin.buffer.read())',str(target)],**kwargs)
            with patch.object(upload_transfer.subprocess,'Popen',side_effect=local_process):
                upload_transfer.upload_file(source,['ssh'],'ignored',events.append)
            self.assertEqual(target.read_bytes(),source.read_bytes())
            self.assertEqual(events[-1],source.stat().st_size)
            self.assertEqual(events,sorted(events))

    def test_broken_upload_does_not_report_success(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source.up1';source.write_bytes(b'x'*(3*1024*1024))
            popen=subprocess.Popen
            with patch.object(upload_transfer.subprocess,'Popen',side_effect=lambda *args,**kwargs:popen([sys.executable,'-c','raise SystemExit(2)'],**kwargs)):
                with self.assertRaises((RuntimeError,BrokenPipeError)):
                    upload_transfer.upload_file(source,['ssh'],'ignored',lambda sent:None)

    def test_remote_size_is_verified_before_complete_and_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'scan.up1';source.write_bytes(b'x'*100)
            events=[];commands=[]
            def execute(args,**kwargs):
                commands.append(args)
                if 'bash -s --' in args[-1]:self.assertEqual(events[-1]['status'],'complete')
                return subprocess.CompletedProcess(args,0,b'')
            with patch.object(backend,'check_connection',return_value='Ready'),patch.object(backend.subprocess,'run',side_effect=execute),patch.object(upload_transfer,'upload_file',side_effect=lambda source,remote,destination,progress:progress(source.stat().st_size)):
                backend._submit_files('researcher',[(source,'scan.up1')],[1],False,lambda text:None,progress=events.append)
            self.assertEqual(events[-1]['status'],'complete')
            self.assertEqual(events[-1]['percent'],100)
            self.assertEqual(events[-1]['sent_bytes'],events[-1]['total_bytes'])
            self.assertTrue(all(event['percent']<100 for event in events[:-1]))
            self.assertEqual(sum('stat -c %s' in args[-1] for args in commands),2)

    def test_failed_verification_prevents_job_submission(self):
        commands=[];events=[]
        def execute(args,**kwargs):
            commands.append(args)
            return subprocess.CompletedProcess(args,1 if 'stat -c %s' in args[-1] else 0,b'')
        with patch.object(backend,'check_connection',return_value='Ready'),patch.object(backend.subprocess,'run',side_effect=execute),patch.object(upload_transfer,'upload_file',side_effect=lambda source,remote,destination,progress:progress(source.stat().st_size)):
            with self.assertRaises(RuntimeError):backend._submit_files('researcher',[],[1],False,lambda text:None,progress=events.append)
        self.assertEqual(events[-1]['status'],'failed')
        self.assertFalse(any('bash -s --' in args[-1] for args in commands))
        self.assertFalse(any(event['status']=='complete' for event in events))


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.session=web.Session();self.server=web.make_server(self.session)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.origin='http://127.0.0.1:'+str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=3)

    def stream(self,**headers):
        return urllib.request.urlopen(urllib.request.Request(self.origin+'/api/events',headers={'X-Kamiak-Token':self.server.token,**headers}),timeout=3)

    def frame(self,response):
        while True:
            line=response.readline().decode()
            if not line:raise AssertionError('Event stream ended')
            if line.startswith('data: '):return json.loads(line[6:])

    def test_stream_pushes_upload_and_log_changes_without_state_requests(self):
        with self.stream() as response:
            self.assertIn('text/event-stream',response.headers['Content-Type'])
            self.assertIsNone(self.frame(response)['upload'])
            self.session.upload_progress(dict(status='uploading',percent=25,sent_bytes=25,total_bytes=100))
            self.assertEqual(self.frame(response)['upload']['percent'],25)
            self.session.log('Input upload in progress')
            self.assertEqual(self.frame(response)['logs'][-1]['text'],'Input upload in progress')

    def test_stream_rejects_missing_header_and_foreign_origins(self):
        for request in [urllib.request.Request(self.origin+'/api/events?token='+self.server.token),urllib.request.Request(self.origin+'/api/events',headers={'X-Kamiak-Token':self.server.token,'Origin':'https://other.example'})]:
            with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request,timeout=3)
            self.assertEqual(error.exception.code,403)

    def test_monitor_runs_once_without_marking_the_app_busy_and_can_be_paused(self):
        self.session.last_monitor=10**20  # Keep the watcher idle during direct assertions.
        self.session.state['run']=dict(jobs={'1':dict(role='Phase 1')},complete=True)
        self.session.state['statuses']={'1':['RUNNING','','0:0']}
        with patch.object(self.session,'perform') as perform:
            self.session.monitor_once();perform.assert_called_once_with('refresh',{})
            self.assertFalse(self.session.state['busy'])
            self.session.set_live(False);self.session.monitor_once();self.assertEqual(perform.call_count,1)
            self.session.set_live(True);self.session.operation_lock.acquire()
            try:self.session.monitor_once()
            finally:self.session.operation_lock.release()
            self.assertEqual(perform.call_count,1)

    def test_unverified_partial_upload_does_not_start_monitoring_or_submission(self):
        self.session.last_monitor=10**20
        self.session.state['run']=dict(jobs={},managed_memory=True,complete=False,monitor_ready=False)
        with patch.object(self.session,'perform') as perform:
            self.session.monitor_once()
            perform.assert_not_called()

    def test_live_toggle_is_authenticated_and_validated(self):
        request=urllib.request.Request(self.origin+'/api/live',headers={'X-Kamiak-Token':self.server.token,'Content-Type':'application/json'},data=b'{"enabled":false}')
        with urllib.request.urlopen(request,timeout=3) as response:self.assertEqual(response.status,200)
        self.assertFalse(self.session.state['live_enabled'])
        with self.assertRaises(ValueError):self.session.set_live('false')
