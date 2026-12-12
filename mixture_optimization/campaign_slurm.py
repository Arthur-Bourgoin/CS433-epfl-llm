"""One shared submission ledger and one admission limit for a campaign."""
from collections import Counter
from datetime import datetime, timedelta
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import time

from filelock import FileLock

from scripts.experiment_checkpoints import load_completed, read_json
from scripts.run_experiment import write_json
from .campaign import Campaign, TERMINAL, checkpoint_ref, now, require
from .campaign_inputs import check_admission_space, check_frozen
from .campaign_results import score_errors, training_errors
from .campaign_retention import maintain_retention
from .design import ROOT, digest


def command(argv):
    return subprocess.check_output(argv, cwd=ROOT, text=True, timeout=60).strip()


class Slurm:
    def __init__(self, resources, run=command):
        self.resources = resources
        self.run = run

    def info(self):
        info = self.run(["sinfo", "--noheader", "--partition", self.resources["partition"],
                         "--Node", "--format", "%P|%a|%G|%c|%m"])
        gpu = re.compile("gpu:" + re.escape(self.resources["gpu_type"]) + r":(\d+)")
        for line in info.splitlines():
            fields = line.strip().split("|")
            match = gpu.search(fields[2]) if len(fields) == 5 else None
            if (match and fields[1] == "up" and fields[3].isdigit()
                    and int(fields[3]) >= self.resources["cpus"] and int(match.group(1)) >= self.resources["gpus"]):
                return info
        raise ValueError("No visible up Slurm partition node matches the requested typed GPUs and CPUs")

    def submit(self, campaign, attempt, dependency=None):
        config = campaign.attempt_config(attempt)
        resources = self.resources
        argv = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--no-requeue",
                "--partition=" + resources["partition"], f"--cpus-per-task={resources['cpus']}",
                "--mem=" + resources["memory"], "--time=" + config["runtime"]["time_limit"],
                f"--gres=gpu:{resources['gpu_type']}:{resources['gpus']}", "--export=ALL",
                f"--chdir={ROOT}", f"--job-name={attempt['job_name']}",
                f"--output={campaign.path / attempt['attempt_id'] / 'slurm-%j.out'}"]
        for field in ("account", "qos", "constraint", "nodelist", "exclude"):
            if resources.get(field):
                argv.append(f"--{field}={resources[field]}")
        if resources.get("exclusive"):
            argv.append("--exclusive")
        if dependency:
            argv += [f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"]
        worker = [sys.executable, "-m", "scripts.mixture_campaign", "worker",
                  "--campaign", str(campaign.path), "--attempt", attempt["attempt_id"]]
        argv += ["--wrap", "exec " + shlex.join(worker)]
        attempt.update(submission_argv=argv, dependency_job_id=dependency)
        campaign.save()
        response = self.run(argv)
        job_id = response.split(";", 1)[0].strip()
        require(bool(re.fullmatch(r"[0-9]+", job_id)), f"Unexpected sbatch response: {response}")
        return job_id

    @staticmethod
    def parse(output):
        jobs = {}
        for line in output.splitlines():
            fields = line.strip().split("|")
            if len(fields) >= 2 and fields[0].isdigit() and fields[1].strip():
                state = fields[1].split()[0].rstrip("+")
                row = {"state": state}
                if len(fields) >= 6:
                    row.update(elapsed_seconds=fields[2], max_rss=fields[3], node=fields[4], exit_code=fields[5])
                jobs[fields[0]] = row
        return jobs

    def query(self, job_ids=(), *, name=None, since=None):
        if not job_ids and name is None:
            return {}
        selector = ["-J", name] if name else ["--jobs", ",".join(job_ids)]
        live = self.parse(self.run(["squeue", "--noheader", "-u", getpass.getuser(),
                                    "--format", "%i|%T", *(selector if name else [])]))
        if not name:
            live = {k: v for k, v in live.items() if k in job_ids}
        if not name and set(job_ids) <= live.keys():
            return live
        period = ["--starttime", (datetime.fromisoformat(since).astimezone() - timedelta(days=1)).date().isoformat()
                  ] if since else []
        try:
            history = self.parse(self.run(["sacct", "--noheader", "--parsable2", "--allocations",
                                           "-u", getpass.getuser(), "--format",
                                           "JobIDRaw,State%32,ElapsedRaw,MaxRSS,NodeList,ExitCode",
                                           *period, *selector]))
        except (subprocess.SubprocessError, OSError):
            if os.environ.get("STAGE1_SCONTROL_ACCOUNTING_FALLBACK") != "1":
                raise
            # Site's slurmdbd is unavailable. Read authoritative controller records,
            # retained for MinJobAge (~18h), and persist terminal evidence in ledger.
            # Never infer success from files or absence from squeue.
            history = {}
            raw = self.run(["scontrol", "show", "job", "--oneliner"])
            for line in raw.splitlines():
                fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S+)", line))
                jid = fields.get("JobId", "")
                if not jid.isdigit() or not fields.get("UserId", "").startswith(getpass.getuser() + "("):
                    continue
                if (name and fields.get("JobName") != name) or (not name and jid not in job_ids):
                    continue
                history[jid] = {"state": fields["JobState"], "node": fields.get("NodeList"),
                    "exit_code": fields.get("ExitCode"), "run_time": fields.get("RunTime"),
                    "start_time": fields.get("StartTime"), "end_time": fields.get("EndTime"),
                    "accounting_source": "scontrol", "max_rss": None,
                    "accounting_limitation": "slurmdbd unavailable; controller retention window only"}
        return {**history, **live}


def outstanding(campaign):
    return [a for a in campaign.state["attempts"] if a["slurm_state"] not in TERMINAL]


def refresh(campaign, slurm):
    active = outstanding(campaign)
    known = slurm.query([a["job_id"] for a in active if a["job_id"]])
    for attempt in active:
        job = attempt["job_id"]
        matches = known if job else slurm.query(name=attempt["job_name"], since=attempt["created_at"])
        if not job and len(matches) == 1:
            job = attempt["job_id"] = next(iter(matches))
        if job in matches:
            attempt["slurm_state"] = matches[job]["state"]
            attempt["slurm"] = matches[job]
            attempt["last_seen_at"] = now()
        elif job:
            attempt["slurm_state"] = "UNKNOWN"
        elif attempt["slurm_state"] != "SUBMITTING":
            attempt["slurm_state"] = "UNKNOWN"
    campaign.save()


def claim_shared(campaign, base):
    """Refuse a second copy of this campaign on the same checkpoint store."""
    directory = base / "mixture_campaigns"
    directory.mkdir(exist_ok=True)
    identity = directory / (campaign.state["campaign_id"] + ".json")
    with FileLock(str(identity) + ".lock"):
        expected = {"campaign": str(campaign.path), "manifest": campaign.state["manifest"]["sha256"]}
        if identity.exists():
            require(read_json(identity) == expected, f"This campaign is already registered elsewhere: {identity}")
        else:
            write_json(identity, expected)


def choose_ready(campaign, base):
    requests, latest = campaign.state["requests"], campaign.latest()
    active = outstanding(campaign)
    limit = campaign.concurrency
    if len(active) >= limit:
        return None
    potential = [logical for logical, operation in requests.items() if logical not in latest or
                 (operation != "train" and latest[logical]["slurm_state"] in TERMINAL)]
    # Stable random priorities are independent of proportions and Python hash randomization.
    # Derive a priority per ID so removing ready or submitted rows keeps the same order.
    potential.sort(key=lambda key: digest([campaign.manifest["design_seed"], key]))
    parents = [k for k in potential if k in campaign.parents]
    children = []
    verified = {}
    for key in potential:
        if key in campaign.parents:
            continue
        row = campaign.children[key]
        parent_id = row["parent_id"]
        if parent_id not in verified:
            verified[parent_id] = campaign.accepted_parent(parent_id, base, allow_active=True)
        parent = verified[parent_id]
        if parent is not None:
            children.append((key, parent))
    n_training_parents = sum(a["phase"] == "pretrain" for a in active)
    n_children = len(active) - n_training_parents
    # Reserve one child slot when there is ready child work and unfinished parent admission.
    if parents and (not children or limit == 1 or n_children or n_training_parents < limit - 1):
        return parents[0], None
    return children[0] if children else (parents[0], None) if parents else None


def admit(campaign, base, slurm, *, production=False):
    refresh(campaign, slurm)
    if production:
        retention = maintain_retention(campaign, base)
        if retention.get("deleted"):
            print(f"Pruned {len(retention['deleted'])} SFT checkpoint payloads", flush=True)
        if retention.get("deferred"):
            print(f"Retention deferred for {len(retention['deferred'])} attempts. See campaign status.", file=sys.stderr)
    submitted = []
    while (ready := choose_ready(campaign, base)) is not None:
        if production:
            try:
                check_admission_space(campaign, base, outstanding_count=len(outstanding(campaign)))
            except ValueError as error:
                print(f"Admission paused: {error}", file=sys.stderr)
                break
        logical, parent = ready
        operation = campaign.state["requests"][logical]
        mode = "pretrain" if parent is None else "sft"
        training = None
        if operation.startswith("eval:"):
            mode, training = "eval", operation.split(":", 1)[1]
        parent_attempt = parent["attempt_id"] if parent else None
        dependency = parent["job_id"] if parent and parent["slurm_state"] != "COMPLETED" else None
        attempt = campaign.prepare_attempt(logical, mode, base, parent=parent_attempt, training=training)
        try:
            attempt["job_id"] = slurm.submit(campaign, attempt, dependency)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            attempt["submission_error"] = str(error)
            campaign.save()
            raise RuntimeError(f"Unconfirmed submission for {attempt['attempt_id']}. The slot remains reserved.") from error
        attempt.update(slurm_state="SUBMITTED", submitted_at=now())
        campaign.save()
        submitted.append(attempt)
    return submitted


def retry(campaign, logical, base, *, force_training=False):
    latest = campaign.latest().get(logical)
    require(latest and latest["slurm_state"] in TERMINAL, "Retry requires a terminal known attempt")
    result = campaign.result(latest)
    if logical in campaign.parents:
        require(campaign.accepted_parent(logical, base) is None, "Successful parent checkpoints are retained")
        # A failed afterok dependency may have produced cancelled child allocations,
        # but a parent that already produced child training evidence needs review.
        used = [a for a in campaign.state["attempts"] if a.get("parent_attempt_id") == latest["attempt_id"]
                and campaign.result(a).get("stages", {}).get("sft", {}).get("status") in {"running", "completed"}]
        require(not used, "A parent used for child training must be investigated in place")
        require(result.get("status") != "completed" or latest["slurm_state"] != "COMPLETED",
                "Completed-but-invalid parent needs manual investigation")
        operation = "retry"
    else:
        successful = next((a for a in campaign.state["attempts"]
                           if a["logical_id"] == logical and a["slurm_state"] == "COMPLETED"
                           and campaign.result(a).get("status") == "completed"), None)
        require(not successful, "Completed child needs no retry or needs manual review if inconsistent")
        require(campaign.accepted_parent(campaign.children[logical]["parent_id"], base),
                "A child retry requires its valid parent")
        train = next((a for a in campaign.state["attempts"] if a["attempt_id"] == latest["training_attempt_id"]), None)
        operation = "retry"
        if train and not force_training and not training_errors(campaign, train, campaign.result(train)):
            ref = checkpoint_ref(train["attempt_id"], "sft", campaign.manifest["recipe"]["sft"]["iterations"])
            try:
                ckpt = load_completed(base, ref, campaign.state["freeze"]["tokenizer"])
                require(ckpt.ledger == campaign.result(train)["compute_ledger"], "SFT checkpoint ledger changed")
                operation = "eval:" + train["attempt_id"]
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f"SFT completed but recovery checkpoint is unavailable: {error}. "
                                 "Review before requesting --force-training.") from error
    campaign.state["requests"][logical] = operation
    campaign.save()


def reconcile(campaign, slurm, aid, *, confirmed_absent=False):
    attempt = next((a for a in outstanding(campaign) if a["attempt_id"] == aid), None)
    require(attempt and not attempt["job_id"], "Reconcile requires an unconfirmed submission")
    matches = slurm.query(name=attempt["job_name"], since=attempt["created_at"])
    require(len(matches) <= 1, "Several Slurm jobs match the reservation. Investigate before continuing.")
    if matches:
        attempt["job_id"], evidence = next(iter(matches.items()))
        attempt.update(slurm_state=evidence["state"], slurm=evidence, last_seen_at=now())
    else:
        require(confirmed_absent, "No Slurm record found. Confirm absence with the cluster before releasing the slot.")
        attempt.update(slurm_state="RECONCILED", reconciled_at=now())
    campaign.save()


def watch(path, base, *, once=False):
    while True:
        campaign = Campaign(path)
        with campaign.lock:
            campaign = Campaign(path)
            check_frozen(campaign, base, storage=False)
            claim_shared(campaign, base)
            for attempt in admit(campaign, base, Slurm(campaign.settings["slurm"]), production=True):
                print(f"{attempt['job_id']} {attempt['phase']} {attempt['logical_id']}", flush=True)
            active = outstanding(campaign)
            # If every remaining reservation is ambiguous, return control to the operator.
            finished = not active or all(a["slurm_state"] in {"SUBMITTING", "UNKNOWN"} for a in active)
            if once or finished:
                return status(campaign)
        time.sleep(campaign.settings["slurm"]["poll_seconds"])


def status(campaign):
    latest = campaign.latest()
    attempts = {a["attempt_id"]: a for a in campaign.state["attempts"]}
    rows = []
    for logical in [*campaign.parents, *campaign.children]:
        attempt = latest.get(logical)
        parent_id = campaign.children.get(logical, {}).get("parent_id")
        runner = {}
        detail = None
        if attempt:
            runner = campaign.result(attempt)
            state = attempt["slurm_state"]
            if state == "COMPLETED":
                if runner.get("status") != "completed":
                    state = "runner_incomplete"
                else:
                    training = attempts[attempt["training_attempt_id"]]
                    trained = campaign.result(training)
                    detail = training_errors(campaign, training, trained)
                    if logical in campaign.children:
                        detail += score_errors(campaign, attempt, runner, training, trained)
                    state = "incompatible_result" if detail else "completed"
            elif state in TERMINAL:
                state = "failed"
        elif logical not in campaign.state["requests"]:
            state = "not_requested"
        elif parent_id and (parent_attempt := latest.get(parent_id)) and parent_attempt["slurm_state"] in TERMINAL:
            state = "waiting_for_parent_review"
        else:
            state = "waiting"
        rows.append({"logical_id": logical, "parent_id": parent_id, "status": state,
                     "attempt_id": attempt["attempt_id"] if attempt else None,
                     "job_id": attempt["job_id"] if attempt else None,
                     "slurm_state": attempt["slurm_state"] if attempt else None,
                     "runner_stage": runner.get("current_stage"),
                     "issues": detail})
    return {"campaign_id": campaign.state["campaign_id"], "counts": dict(Counter(row["status"] for row in rows)),
            "outstanding": len(outstanding(campaign)), "concurrency_limit": campaign.concurrency,
            "retention": campaign.state.get("retention"),
            "requested": len(campaign.state["requests"]), "rows": rows}


def worker(campaign, base, aid):
    attempt = next((a for a in campaign.state["attempts"] if a["attempt_id"] == aid), None)
    job = os.environ.get("SLURM_JOB_ID")
    require(attempt and job and os.environ.get("SLURM_JOB_NAME") == attempt["job_name"]
            and attempt["job_id"] in (None, job) and attempt["slurm_state"] not in TERMINAL,
            "This worker requires the matching reserved Slurm allocation")
    verify_config = campaign.attempt_config(attempt)
    check_frozen(campaign, base, worker=True, storage=False)
    directory = campaign.path / aid
    worker_file = directory / "campaign_worker.json"
    provenance = {"attempt_id": aid, "job_id": job, "data_id": campaign.state["freeze"]["data_id"],
                  "source": campaign.state["freeze"]["source"], "started_at": now(),
                  "host": os.uname().nodename, "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST"),
                  "mode": verify_config["mode"]}
    with worker_file.open("x") as stream:
        json.dump(provenance, stream, indent=2)
        stream.write("\n")
    subprocess.run([sys.executable, "-m", "scripts.run_experiment", "--config", str(directory / "config.json")],
                   cwd=ROOT, check=True)
