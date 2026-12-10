"""Validate protocol-compliant pilot and launch the other 59 SFT repetitions."""
import json
import os
from pathlib import Path
import subprocess

from scripts.variance_plan import ROOT, write


def main():
    plan = json.loads((ROOT/"plan.json").read_text())
    pilot = Path(plan["pilot"])
    result = json.loads(pilot.with_name("results.json").read_text())
    assert result["status"] == "completed"
    assert result["additional_training_flops"] == 60046741314994176
    assert result["compute_ledger"]["stages"][-1]["step"] == 148
    assert len(pilot.with_name("outputs.jsonl").read_text().splitlines()) == 638
    assert result["provenance"]["precision"] == "torch.bfloat16"
    assert len(result["provenance"]["cuda_rank_mapping"]) == 8
    target = ROOT/"sft_submission.json"
    if target.exists(): raise FileExistsError(target)
    env={**os.environ,"SLURM_CUSTOM_ENV_NOFEEDBACK":"1"}
    command=["sbatch","--parsable","--array=1-59%15","--job-name=arthur_var_sft",
             f"--chdir={Path.cwd()}","--output=results/arthur-sft-%A_%a.log",
             "runs/slurm_variance_decomposition.sh","sft"]
    job=subprocess.check_output(command,env=env,text=True).strip().split(";")[0]
    assert job.isdigit(),job
    write(target,{"array":job,"pilot_included":result["id"],"other_repetitions":59})
    submission=json.loads((ROOT/"submission.json").read_text())
    collect_command=["sbatch","--parsable",f"--dependency=afterany:{job}:{submission['inference_array']}",
                     f"--chdir={Path.cwd()}","--job-name=arthur_var_analysis",
                     "--output=results/arthur-analysis-%j.log","runs/slurm_variance_analysis.sh"]
    analysis=subprocess.check_output(collect_command,env=env,text=True).strip().split(";")[0]
    assert analysis.isdigit(),analysis
    write(ROOT/"analysis_submission.json",{"analysis_job":analysis,"sft_array":job,"inference_array":submission["inference_array"]})
    print(f"Pilot validated; launched SFT array {job}")


if __name__ == "__main__": main()
