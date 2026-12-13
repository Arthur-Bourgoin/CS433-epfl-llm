"""Export a read-only full-campaign snapshot and ranked percentage-point CSV."""
import csv
import json
from collections import Counter
from pathlib import Path
import shutil


def main():
    source = Path("experiments/campaign_joint_mixture")
    target = Path("results/stage1_campaign")
    target.mkdir(parents=True, exist_ok=True)
    observations = json.loads((source / "observations.json").read_text())
    state = json.loads((source / "campaign.json").read_text())
    rows = sorted(observations["observations"], key=lambda r: r["scores_pp"]["overall"], reverse=True)
    assert len(rows) == 732 and len(state["attempts"]) == 792
    assert len(observations["exclusions"]) == 36
    for name in ["observations.json", "campaign.json"]:
        shutil.copy2(source / name, target / name)
    exported = []
    for rank, row in enumerate(rows, 1):
        record = {"rank": rank, "id": row["logical_experiment_id"], "attempt": row["attempt_id"],
                  "parent": row["parent_id"], "tranche": row["tranche"], "kind": row["kind"],
                  **{f"{k}_pp":v for k,v in row["scores_pp"].items()}}
        for name, proportion in zip(observations["source_order"]["pretraining"],row["p"]):
            record[f"pretrain_{name}"] = proportion
        for name, proportion in zip(observations["source_order"]["sft"],row["q"]):
            record[f"sft_{name}"] = proportion
        exported.append(record)
    with (target / "ranked_results.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(exported[0]),lineterminator="\n")
        writer.writeheader(); writer.writerows(exported)
    (target / "exclusions.json").write_text(json.dumps(observations["exclusions"],indent=2)+"\n")
    counts = Counter(a["slurm_state"] for a in state["attempts"])
    best = rows[0]
    lines = ["# Stage 1 — full campaign results", "",
        f"Design: `{observations['design_id']}`. Scores are percentage points, mixtures are fractions.", "",
        "24/24 pretraining parents completed; 732/768 SFT children completed; 36 SFT attempts failed.",
        f"Controller states: {dict(counts)}. Mandatory and optional tranches were requested.",
        "Failed attempts are excluded, not scored as zero. Log inspection found `OSError: [Errno 116] Stale file handle` in all 36 failed SFT runs.",
        "No retry was launched as part of this result export.", "",
        "## Best observed configurations", "", "| Rank | Parent | Final score /100 |", "|---|---|---:|"]
    lines += [f"| {i} | {r['parent_id']} | {r['scores_pp']['overall']:.4f} |" for i,r in enumerate(rows[:10],1)]
    lines += ["", "## Best observed run", "", f"Logical ID: `{best['logical_experiment_id']}`.",
        f"Checkpoint tag: `{best['attempt_id']}` (step 148, retained in top20).",
        f"Requested pretraining mixture (FineWeb/FineMath/CodeParrot): {best['p']}.",
        "Requested SFT mixture:", "", "```json",
        json.dumps(dict(zip(observations["source_order"]["sft"],best["q"])),indent=2), "```", "",
        "Benchmark scores:", "", "```json",json.dumps(best["scores_pp"],indent=2),"```", "",
        "Requested pretraining shares differ from executed shares after packing; consult `pretrain_exposure` in observations.json.",
        "The best run is selected among 732 evaluations, not a confirmed repeat mean. Compare shared SFT configurations and repeat finalists before asserting a robust gain.", "",
        "## Storage and accounting", "",
        f"Retained successful SFT checkpoints: {len(state['retention']['kept'])}; all parent checkpoints and optimizer shards remain on the shared store.",
        "Recorded exploration compute counts shared parents once. Failed runs may have uncheckpointed compute; see exploration_compute in observations.json.",
        "Full original attempt logs, per-item outputs and retained weights remain under `/vast/alili/cs433-stage1/`.",
        "This directory is a result snapshot. Do not launch a controller from its copied campaign state."]
    (target / "README.md").write_text("\n".join(lines)+"\n")
    print(f"Exported {len(rows)} scored observations and 36 exclusions to {target}")


if __name__ == "__main__": main()
