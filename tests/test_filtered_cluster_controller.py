import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts.filtered_cluster_controller import review


class ControllerReviewTests(unittest.TestCase):
    def run_review(self, status_value='completed', error=0.001):
        campaign = MagicMock()
        campaign.selection.return_value = ['parent', 'child']
        campaign.children = {'child': {}}
        campaign.settings = {'slurm': {}}
        campaign.state = {'attempts': [
            {'attempt_id': 'parent-a1', 'phase': 'pretrain', 'job_id': '1'},
            {'attempt_id': 'child-a1', 'phase': 'sft', 'job_id': '2'}]}
        campaign.result.return_value = {'pretrain_exposure': {'sources': {
            'fineweb': {'actual_input_proportion': .2 + error, 'requested_proportion': .2}}}}
        rows = [{'logical_id': key, 'attempt_id': key + '-a1', 'status': status_value,
                 'slurm_state': 'COMPLETED' if status_value == 'completed' else 'RUNNING'}
                for key in ['parent', 'child']]
        with tempfile.TemporaryDirectory() as tmp, \
                patch('scripts.filtered_cluster_controller.Campaign', return_value=campaign), \
                patch('scripts.filtered_cluster_controller.Slurm'), \
                patch('scripts.filtered_cluster_controller.refresh'), \
                patch('scripts.filtered_cluster_controller.status', return_value={'rows': rows}), \
                patch('scripts.filtered_cluster_controller.write_observations', return_value={
                    'observations': [{'logical_experiment_id': 'child'}]}):
            result = review(Path(tmp), 'production-pilot', False)
            if result:
                evidence = json.loads((Path(tmp) / 'production-pilot-autonomous-review.json').read_text())
                self.assertTrue(evidence['passed'])
            return result

    def test_valid_pilot_writes_review(self):
        self.assertTrue(self.run_review())

    def test_incomplete_pilot_waits(self):
        self.assertFalse(self.run_review(status_value='waiting'))

    def test_failed_pilot_blocks(self):
        with self.assertRaises(ValueError):
            self.run_review(status_value='failed')

    def test_mixture_error_blocks_approval(self):
        with self.assertRaises(ValueError):
            self.run_review(error=.01)


if __name__ == '__main__':
    unittest.main()
