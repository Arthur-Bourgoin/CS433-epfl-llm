"""Summarize measured pilot artifacts and storage without changing campaign behavior."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil


def main():
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    reports = {}
    for name in ["campaign_joint_mixture_smoke", "campaign_joint_mixture"]:
        root = Path("experiments") / name
        state = json.loads((root / "campaign.json").read_text())
        rows, events = [], []
        for attempt in state["attempts"]:
            directory = root / attempt["attempt_id"]
            path = directory / "results.json"
            if not path.exists(): continue
            r = json.loads(path.read_text())
            runtime=r.get("runtime",{})
            for field,delta in [("started_at",1),("finished_at",-1)]:
                if runtime.get(field): events.append((datetime.fromisoformat(runtime[field]).timestamp(),delta))
            log=(directory/"train.log").read_text() if (directory/"train.log").exists() else ""
            checkpoints={}
            for kind,item in r.get("checkpoint_retention",{}).items():
                d=Path(item["directory"])
                checkpoints[kind]={"status":item["status"],"bytes":sum(p.stat().st_size for p in d.glob("*") if p.is_file()) if d.exists() else 0,
                                   "optimizer_shards":len(list(d.glob("optim_*_rank*.pt"))),"path":str(d)}
            outputs=directory/"outputs.jsonl"
            row={"attempt":attempt["attempt_id"],"logical":attempt["logical_id"],"job":attempt["job_id"],
                 "status":r["status"],"host":runtime.get("host"),"wall_seconds":runtime.get("wall_seconds"),
                 "stage_seconds":{k:v.get("wall_seconds") for k,v in r.get("stages",{}).items()},
                 "peak_gpu_memory_mib":re.findall(r"Peak memory usage: ([0-9.]+)MiB",log),
                 "official_items":len(outputs.read_text().splitlines()) if outputs.exists() else 0,
                 "compute":r.get("compute"),"lineage_compute":r.get("lineage_compute"),
                 "benchmarks":r.get("benchmarks"),"checkpoints":checkpoints,
                 "pretrain_exposure":r.get("pretrain_exposure"),"sft_exposure":r.get("sft_exposure"),
                 "sft_calibration":r.get("sft_calibration"),"error":r.get("error")}
            rows.append(row)
        running=peak=0
        for _,delta in sorted(events): running+=delta; peak=max(peak,running)
        reports[name]={"concurrency_cap":state.get("concurrency_limit",state["settings"]["slurm"]["concurrency"]),
                       "peak_from_observed_intervals":peak,"sft_top_k":state["settings"]["sft_top_k"],
                       "pilot_approved_at":state.get("pilot_approved_at"),"requested_logical_ids":list(state["requests"]),
                       "retention":state.get("retention"),"attempts":rows}
    storage={}
    for label,path in [("checkpoints",base),("prepared_data",base/"data"),("results",Path.cwd()),("compilation_cache",Path("/tmp"))]:
        storage[label]={"resolved_path":str(path.resolve()),"free_gib":shutil.disk_usage(path).free/2**30}
    output=Path("results/stage1_cluster/pilot_evidence.json")
    output.write_text(json.dumps({"campaigns":reports,"storage":storage,"quota_verified":False,
        "MaxRSS_available":False,"accounting":"scontrol fallback, slurmdbd unavailable"},indent=2)+"\n")
    print(output)


if __name__ == "__main__": main()
