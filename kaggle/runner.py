# Kaggle kernel entry point rendered by kaggle/run_chain.py. Do not edit the copies in build/.
# Clones the repo at GIT_REF, installs missing packages and runs the kernel's steps. Steps in
# the same group run at the same time (one per GPU); groups run one after another.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CONFIG = json.loads(r"""__CONFIG__""")

REPO_URL = "https://github.com/KhangDaoz/SkinShift.git"
repo = Path("/tmp/skinshift")
work = Path("/kaggle/working")
env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
subprocess.run(
    ["git", "clone", "--depth", "1", "--branch", CONFIG["git_ref"], REPO_URL, str(repo)],
    env=env,
    check=True,
)
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
).stdout.strip()
print("commit", commit, flush=True)
if CONFIG["pip"]:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *CONFIG["pip"]], check=True)
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
(work / "pip-freeze.txt").write_text(freeze.stdout)

run_env = dict(
    env,
    PYTHONPATH=str(repo / "src"),
    SKINSHIFT_KERNEL=CONFIG["kernel"],
    PYTHONUNBUFFERED="1",
)
summary = {"kernel": CONFIG["kernel"], "git_ref": CONFIG["git_ref"], "commit": commit, "steps": []}
for group in CONFIG["groups"]:
    procs = []
    for step in group:
        cmd = [sys.executable]
        if step.get("nproc", 1) > 1:
            cmd += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={step['nproc']}",
            ]
        cmd += [
            step["script"],
            "--data-dir", "/kaggle/input",
            "--inputs", "/kaggle/input",
            "--output-dir", str(work / step["name"]),
            "--config", step["config"],
            *step.get("args", []),
        ]  # fmt: skip
        if CONFIG["smoke"]:
            cmd.append("--smoke")
        step_env = dict(run_env, **step.get("env", {}))
        log = open(work / f"{step['name']}.stdout.txt", "w")  # noqa: SIM115
        print("run", " ".join(cmd), step.get("env", {}), flush=True)
        procs.append(
            (
                step,
                subprocess.Popen(cmd, cwd=repo, env=step_env, stdout=log, stderr=subprocess.STDOUT),
                log,
                time.time(),
            )
        )
    failed = []
    for step, proc, log, start in procs:
        code = proc.wait()
        log.close()
        summary["steps"].append(
            {"name": step["name"], "returncode": code, "seconds": round(time.time() - start, 1)}
        )
        print(step["name"], "exit", code, flush=True)
        print((work / f"{step['name']}.stdout.txt").read_text()[-3000:], flush=True)
        if code != 0:
            failed.append(step["name"])
    (work / "kernel-summary.json").write_text(json.dumps(summary, indent=2))
    if failed:
        raise SystemExit(f"Steps failed: {failed}")
print("kernel done", flush=True)
