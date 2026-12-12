"""Site adaptation tests; campaign design/admission and training remain unchanged."""
import getpass
import os
import subprocess
import unittest
from unittest.mock import patch

from mixture_optimization.campaign_slurm import Slurm


class FallbackTests(unittest.TestCase):
    def run_command(self, argv):
        if argv[0] == "squeue": return ""
        if argv[0] == "sacct": raise subprocess.CalledProcessError(1,argv)
        if argv[0] == "scontrol":
            return (f"JobId=123 JobName=pilot UserId={getpass.getuser()}(1592) JobState=COMPLETED ExitCode=0:0 NodeList=node1 RunTime=00:01:00\n"
                    "JobId=456 JobName=other UserId=someone_else(99) JobState=COMPLETED ExitCode=0:0")
        raise AssertionError(argv)

    def test_authoritative_completed_and_no_invented_success(self):
        with patch.dict(os.environ, {"STAGE1_SCONTROL_ACCOUNTING_FALLBACK":"1"}):
            s = Slurm({},run=self.run_command)
            result=s.query(["123","999"])
            self.assertEqual(result["123"]["state"],"COMPLETED")
            self.assertEqual(result["123"]["accounting_source"],"scontrol")
            self.assertNotIn("999",result)
            self.assertEqual(list(s.query(name="pilot")),["123"])

    def test_opt_in_only(self):
        with patch.dict(os.environ, {"STAGE1_SCONTROL_ACCOUNTING_FALLBACK":"0"}):
            with self.assertRaises(subprocess.CalledProcessError):
                Slurm({},run=self.run_command).query(["123"])


if __name__ == "__main__": unittest.main()
