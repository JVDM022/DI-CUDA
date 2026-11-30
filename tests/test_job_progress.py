"""Parse actual HPC log format without double-counting cumulative GPU updates."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('kamiak_progress', Path(__file__).parents[1]/'desktop/kamiak_di.py')
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


class ProgressTests(unittest.TestCase):
    def test_cumulative_counters_across_two_gpus(self):
        text = 'UP data: (2000, 60, 60); run: 2,000 patterns; detector: {}\nGPU 0: completed 256 patterns\nGPU 1: completed 256 patterns\nGPU 0: completed 768 patterns\n'
        result = backend.parse_pattern_progress(text)
        self.assertEqual(result['completed'], 1024)
        self.assertEqual(result['percent'], 51.2)
        self.assertFalse(result['matching_complete'])
        self.assertIsNone(backend.parse_pattern_progress('GPU 0 projected 100/200'))
        self.assertEqual(backend.parse_pattern_progress(text.split('GPU')[0])['stage'], 'Preparing dictionary')

    def test_remote_filter_preserves_latest_gpu_counts_and_total(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'kikuchipyCUDA/dictionary-indexing-cuda'
            root.mkdir(parents=True)
            (root/'dictionary-indexing-123.log').write_text('UP data: (1000, 60, 60); run: 1,000 patterns; detector: {}\nGPU 0: completed 200 patterns\nGPU 1: completed 300 patterns\nGPU 0: completed 700 patterns\n')
            def remote(user, command, **kwargs):
                # Use the real shell filter on a temporary tree, without SSH.
                command = command.replace('"$HOME/kikuchipyCUDA/dictionary-indexing-cuda"', "'"+str(root)+"'")
                return subprocess.check_output(['bash','-c',command], text=True)
            with patch.object(backend,'ssh_command',side_effect=remote):
                result = backend.job_progress('researcher',{'123':{'role':'Phase 1'},'456':{'role':'Phase 2'},'789':{'role':'Merge'}})
            self.assertEqual(result['123']['completed'],1000)
            self.assertTrue(result['123']['matching_complete'])
            self.assertNotIn('456',result)
            self.assertNotIn('789',result)

    def test_untrusted_job_ids_cannot_be_used_as_shell_commands(self):
        with self.assertRaises(ValueError):
            backend.job_progress('researcher',{'1; touch bad':{'role':'Phase 1'}})
