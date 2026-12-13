"""Render and run the SkinShift Kaggle kernel chain from a local machine.

    uv run --extra cpu --with six python kaggle/run_chain.py --git-ref <ref> [--smoke]
        [--only K0 G1 ...] [--render-only]

Kernels are pushed in dependency order. A kernel is pushed only when every kernel it reads is
complete. Status is polled every 60 s. A GPU kernel is never pushed twice: a new version does
not cancel a queued one, and the account has only two batch GPU sessions. --running adopts
kernels pushed earlier. The output of each kernel is downloaded to
runs/kaggle-<slug>-v<version>/ as soon as it completes.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

USER = "khangdaoz"
ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle" / "build"
RUNS = ROOT / "runs"
HAM = "kmader/skin-cancer-mnist-ham10000"
PAD = "mahdavi1202/skin-cancer"
WEIGHTS = f"{USER}/skinshift-gated-weights"
BACKBONES = ["efficientnet_b3", "dinov3_convnext_tiny", "dinov3_vitb16", "siglip2_base"]
# Derm Foundation is left out of the chain (ADR 0007).
TABPFN_PIP = ["tabpfn==10.3.0", "scikit-learn==1.6.1"]
CPU = ["lr", "knn", "svm"]
GPU = ["xgboost", "tabpfn"]


def step(name, script, config, args=(), env=None, nproc=1):
    return {"name": name, "script": f"scripts/{script}", "config": f"configs/{config}",
            "args": list(args), "env": env or {}, "nproc": nproc}  # fmt: skip


def kernels() -> dict[str, dict]:
    """Kernel id -> slug, inputs, hardware and steps (plan, Sơ đồ kernel)."""
    ks = {
        "K0": {
            "slug": "skinshift-splits", "gpu": False, "datasets": [HAM, PAD], "needs": [],
            "groups": [[step("prepare_splits", "prepare_splits.py", "prepare_splits.json")]],
        },
        "G1": {
            "slug": "skinshift-features", "gpu": True, "datasets": [HAM, PAD, WEIGHTS],
            "needs": ["K0"],
            "groups": [[
                step("extract_features", "extract_features.py", "extract_features.json",
                     ["--device", "cuda", "--weights-dir", "/kaggle/input"], nproc=2),
            ]],
        },
        "G2": {
            "slug": "skinshift-e1-gpu", "gpu": True, "datasets": [WEIGHTS], "needs": ["K0", "G1"],
            "pip": TABPFN_PIP,
            "groups": [[step("train_domain_shift_gpu", "train_domain_shift.py",
                             "train_domain_shift.json",
                             ["--backbones", *BACKBONES, "--classifiers", *GPU, "--device", "cuda",
                              "--evaluate-test"], nproc=2)]],
        },
        "K1": {
            "slug": "skinshift-e1-collect", "gpu": False, "datasets": [],
            "needs": [f"P1-{b}" for b in BACKBONES] + ["G2"],
            "groups": [[step("collect_domain_shift", "collect_domain_shift.py",
                             "collect_domain_shift.json", ["--evaluate-test"])]],
        },
        "P2": {
            "slug": "skinshift-e2-cpu", "gpu": False, "datasets": [], "needs": ["K0", "G1", "K1"],
            "groups": [[step("train_clinical_cpu", "train_clinical.py", "train_clinical.json",
                             ["--classifiers", *CPU, "--evaluate-test"])]],
        },
        "G3": {
            "slug": "skinshift-e2-gpu", "gpu": True, "datasets": [WEIGHTS],
            "needs": ["K0", "G1", "K1"], "pip": TABPFN_PIP,
            "groups": [[step("train_clinical_gpu", "train_clinical.py", "train_clinical.json",
                             ["--classifiers", *GPU, "--device", "cuda", "--evaluate-test"],
                             nproc=2)]],
        },
        "P3": {
            "slug": "skinshift-e3", "gpu": False, "datasets": [], "needs": ["K1"],
            "groups": [[step("evaluate_conformal", "evaluate_conformal.py",
                             "evaluate_conformal.json", ["--evaluate-test"])]],
        },
        "P4": {
            "slug": "skinshift-errors", "gpu": False, "datasets": [HAM, PAD],
            "needs": ["K0", "G1", "K1"],
            "groups": [[step("analyze_errors", "analyze_errors.py", "analyze_errors.json",
                             ["--evaluate-test"])]],
        },
        "K2": {
            "slug": "skinshift-e2-collect", "gpu": False, "datasets": [], "needs": ["P2", "G3"],
            "groups": [[step("collect_clinical", "collect_clinical.py", "collect_clinical.json",
                             ["--evaluate-test"])]],
        },
    }  # fmt: skip
    for b in BACKBONES:
        ks[f"P1-{b}"] = {
            "slug": f"skinshift-e1-cpu-{b.replace('_', '-')}", "gpu": False, "datasets": [],
            "needs": ["K0", "G1"],
            "groups": [[step(f"train_domain_shift_cpu_{b}", "train_domain_shift.py",
                             "train_domain_shift.json",
                             ["--backbones", b, "--classifiers", *CPU, "--evaluate-test"])]],
        }  # fmt: skip
    return ks


def render(kid: str, spec: dict, all_specs: dict, git_ref: str, smoke: bool) -> Path:
    out = BUILD / spec["slug"]
    out.mkdir(parents=True, exist_ok=True)
    config = {"git_ref": git_ref, "smoke": smoke, "kernel": f"{USER}/{spec['slug']}",
              "pip": spec.get("pip", []), "groups": spec["groups"]}  # fmt: skip
    template = (ROOT / "kaggle" / "runner.py").read_text()
    (out / "run.py").write_text(template.replace("__CONFIG__", json.dumps(config, indent=1)))
    meta = {
        "id": f"{USER}/{spec['slug']}",
        "title": spec["slug"],
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_internet": True,
        "dataset_sources": spec["datasets"],
        "kernel_sources": [f"{USER}/{all_specs[n]['slug']}" for n in spec["needs"]],
        "competition_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def kaggle(*args: str, attempts: int = 6) -> str:
    """Run the Kaggle CLI, backing off on rate limits (HTTP 429)."""
    cmd = ["kaggle", *args]
    for attempt in range(attempts):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout
        if "429" not in res.stdout + res.stderr or attempt == attempts - 1:
            break
        wait = 60 * (attempt + 1)
        print(f"rate limited; retry in {wait} s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"{' '.join(cmd)} failed: {res.stdout}{res.stderr}")


def status(slug: str) -> str:
    out = kaggle("kernels", "status", f"{USER}/{slug}")
    match = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
    return match.group(1).upper() if match else out.strip()


def push(path: Path, gpu: bool) -> int:
    """Push a kernel; GPU kernels ask for T4 x2 explicitly instead of the default accelerator."""
    extra = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
    out = kaggle("kernels", "push", "-p", str(path), *extra)
    match = re.search(r"version (\d+)", out)
    if not match:
        raise RuntimeError(f"Push failed for {path}: {out}")
    return int(match.group(1))


def download(slug: str, version: int | str) -> Path:
    """Download into a new directory. Versions restart at 1 after a delete, so a taken name
    gets a numeric suffix instead of being reused."""
    dest = RUNS / f"kaggle-{slug}-v{version}"
    n = 1
    while dest.exists():
        n += 1
        dest = RUNS / f"kaggle-{slug}-v{version}-{n}"
    dest.mkdir(parents=True)
    kaggle("kernels", "output", f"{USER}/{slug}", "-p", str(dest))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-ref", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="*", help="Kernel ids to run; others count as done.")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument(
        "--running", nargs="*", default=[], help="Kernel ids already pushed; wait, do not push."
    )
    parser.add_argument("--poll", type=int, default=60)
    parser.add_argument("--queue-timeout", type=int, default=300)
    args = parser.parse_args()
    specs = kernels()
    paths = {k: render(k, s, specs, args.git_ref, args.smoke) for k, s in specs.items()}
    if args.render_only:
        print(f"Rendered {len(paths)} kernels in {BUILD}")
        return
    todo = list(args.only) if args.only else list(specs)
    done = {k for k in specs if k not in todo}
    log_path = RUNS / f"kaggle-chain-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    RUNS.mkdir(exist_ok=True)
    chain = {"git_ref": args.git_ref, "smoke": args.smoke, "kernels": {}}
    running: dict[str, dict] = {}
    for k in args.running:
        # Already pushed by hand: follow its latest version instead of pushing again.
        running[k] = {"version": "latest", "pushed": time.time(), "retries": 0}
        chain["kernels"][k] = {"slug": specs[k]["slug"], "version": "latest", "status": "ADOPTED"}

    def save() -> None:
        log_path.write_text(json.dumps(chain, indent=2) + "\n")

    def start(k: str) -> None:
        version = push(paths[k], specs[k]["gpu"])
        running[k] = {"version": version, "pushed": time.time(), "retries": 0}
        chain["kernels"][k] = {"slug": specs[k]["slug"], "version": version, "status": "PUSHED"}
        print(f"push {k} {specs[k]['slug']} v{version}", flush=True)
        save()

    while len(done) < len(specs):
        gpu_busy = any(specs[k]["gpu"] for k in running)
        for k in todo:
            if k in done or k in running or not all(n in done for n in specs[k]["needs"]):
                continue
            if specs[k]["gpu"] and gpu_busy:
                continue  # Kaggle runs one GPU kernel at a time.
            start(k)
            gpu_busy = gpu_busy or specs[k]["gpu"]
        if not running:
            raise SystemExit(f"Nothing runnable; done={sorted(done)}")
        time.sleep(args.poll)
        for k in list(running):
            info, slug = running[k], specs[k]["slug"]
            state = status(slug)
            chain["kernels"][k]["status"] = state
            if state == "COMPLETE":
                dest = download(slug, info["version"])
                chain["kernels"][k]["output"] = str(dest.relative_to(ROOT))
                print(f"done {k} v{info['version']} -> {dest}", flush=True)
                done.add(k)
                del running[k]
            elif state in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
                dest = download(slug, info["version"])
                save()
                raise SystemExit(f"{k} {slug} v{info['version']} ended {state}; log in {dest}")
            elif (
                state == "QUEUED"
                and not info.get("warned")
                and (time.time() - info["pushed"] > args.queue_timeout)
            ):
                # Pushing again does not cancel the queued version: it takes a second GPU
                # session (the account has two) and deleting the kernel triggers rate limits.
                print(f"{k} still queued after {args.queue_timeout} s; waiting", flush=True)
                info["warned"] = True
        save()
    print(f"Chain complete. Log: {log_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
