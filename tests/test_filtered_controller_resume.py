import unittest
from unittest.mock import patch
import shlex
from runs.filtered_controller_resume import normalize_waiting_children


class ResumeStatusTests(unittest.TestCase):
    def test_explicit_retry_waits_without_hiding_new_failure(self):
        view = self.view('completed')
        view['rows'][1].update(status='failed', attempt_id='child-a1')
        for operation in ['retry', 'eval:child-a1']:
            self.assertEqual(normalize_waiting_children(view, {'child': operation})['rows'][1]['status'], 'waiting')
        # Admission resets the request to train: a subsequently failed attempt
        # must still stop the controller rather than retrying indefinitely.
        self.assertEqual(normalize_waiting_children(view, {'child': 'train'})['rows'][1]['status'], 'failed')
        view['rows'][0]['status'] = 'incompatible_result'
        self.assertEqual(normalize_waiting_children(view, {'child': 'retry'})['rows'][1]['status'], 'failed')

    def test_worker_cleanup_wrap_preserves_arguments(self):
        from mixture_optimization.campaign_slurm import Slurm
        from runs.filtered_controller_resume import install_worker_cleanup
        original = Slurm.submit
        argv = ['sbatch', '--mem=512G', '--wrap', 'exec python -m scripts.mixture_campaign worker --campaign /some/path --attempt a1']
        with patch.object(Slurm, 'submit', lambda self: self.run(argv)):
            install_worker_cleanup()
            instance = Slurm({}, run=lambda args: args)
            result = instance.submit()
            self.assertEqual(result[:3], argv[:3])
            self.assertEqual(shlex.split(result[3]), ['exec', 'bash', 'runs/filtered_worker_with_cleanup.sh',
                'python', '-m', 'scripts.mixture_campaign', 'worker', '--campaign', '/some/path', '--attempt', 'a1'])
        self.assertIs(Slurm.submit, original)

    def view(self, parent_status, issues=None):
        return {'rows': [
            {'logical_id': 'parent', 'status': parent_status, 'issues': issues},
            {'logical_id': 'child', 'parent_id': 'parent',
             'status': 'waiting_for_parent_review', 'attempt_id': None}]}

    def test_completed_parent_waits_for_admission(self):
        original = self.view('completed')
        self.assertEqual(normalize_waiting_children(original)['rows'][1]['status'], 'waiting')
        self.assertEqual(original['rows'][1]['status'], 'waiting_for_parent_review')

    def test_unvalidated_parent_still_blocks(self):
        for state in ['failed', 'runner_incomplete', 'incompatible_result', 'waiting']:
            self.assertEqual(normalize_waiting_children(self.view(state))['rows'][1]['status'],
                             'waiting_for_parent_review')
        self.assertEqual(normalize_waiting_children(self.view('completed', ['invalid']))['rows'][1]['status'],
                         'waiting_for_parent_review')


if __name__ == '__main__':
    unittest.main()
