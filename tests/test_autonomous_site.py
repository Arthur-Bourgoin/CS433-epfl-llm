import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from runs import autonomous_site_worker as worker


class BindingTests(unittest.TestCase):
    def test_scientific_rank_visibility(self):
        for evaluate,expected in [(False,'0,1,2,3'),(True,'0')]:
            with self.subTest(evaluate=evaluate), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'manifest.json';path.write_text(json.dumps({'trials':[{'ranks':4}]}))
                args=['wrapper','--manifest',str(path)] + (['--step','148'] if evaluate else [])
                with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7','SLURM_JOB_ID':'999999999'}), patch('sys.argv',args), patch.object(worker.subprocess,'run') as run:
                    run.return_value.returncode=0
                    with self.assertRaises(SystemExit) as result:worker.main()
                    self.assertEqual(result.exception.code,0)
                    self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],expected)
                    self.assertEqual(run.call_args.args[0][1:3],['-m','runs.final_autonomous_worker'])

    def test_insufficient_allocated_devices_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.json';path.write_text(json.dumps({'trials':[{'ranks':4}]}))
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1'}), patch('sys.argv',['wrapper','--manifest',str(path)]):
                with self.assertRaises(RuntimeError):worker.main()


if __name__=='__main__':unittest.main()
