"""Run training sweeps on Modal (one GPU container per run; results saved to the "pace-runs" volume).

Usage:
    pip install modal && modal setup                                  # one-time
    modal run modal_app.py --critics mixed --sizes 1024 --seeds 0 --total-decisions 81920   # timing test
    modal run --detach modal_app.py --submit                          # full sweep (4 arms x 3 sizes x 3 seeds)
    modal run --detach modal_app.py --gpu T4                          # any Modal GPU: T4, L4, A10G, L40S,
                                                                      # A100-40GB, A100-80GB, H100, H200, B200
    modal volume get pace-runs / ./runs                               # download CSVs + checkpoints

For long sweeps use --detach --submit: every run is handed to Modal up front and the command exits, so
closing the terminal or laptop is safe. Without --submit it waits and prints a per-run summary, but in
detached mode Modal only guarantees the last call survives a disconnect, so keep the terminal open then.
Relaunching is safe: runs whose CSV already has every update are skipped; unfinished ones restart.
One failed run does not stop the others, and a run lost to a Modal-side failure is retried twice.
"""
import modal

app = modal.App("pace")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy", "numba", "torch", "pyyaml")
         .add_local_dir(".", "/root/pace", ignore=["runs*", "__pycache__", ".git"]))
vol = modal.Volume.from_name("pace-runs", create_if_missing=True)


@app.function(image=image, gpu="L4", timeout=24 * 3600, volumes={"/runs": vol}, retries=2)
def train(critic: str, C: int, seed: int, total_decisions: int = 0) -> str:
    import csv
    import math
    import os
    import subprocess
    import sys
    os.chdir("/root/pace")
    sys.path.insert(0, "/root/pace")          # so `agent` is importable (chdir alone doesn't do it)
    from agent.config import load_config

    name = f"{critic}_c{C}_s{seed}"
    cfg = load_config("config.yaml")
    needed = math.ceil((total_decisions or cfg["total_decisions"][C]) / cfg["ppo"]["rollout_decisions"])
    csv_path = f"/runs/{name}.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            if sum(1 for _ in csv.DictReader(f)) >= needed:
                return f"{name}: already done, skipped"

    cmd = ["python", "-m", "scripts.train", "--critic", critic, "--cache-size", str(C),
           "--seed", str(seed), "--device", "cuda", "--out-dir", "/runs"]
    if total_decisions:
        cmd += ["--total-decisions", str(total_decisions)]
    subprocess.run(cmd, check=True)
    vol.commit()
    return f"{name}: finished"


@app.local_entrypoint()
def main(critics: str = "standard privileged mixed reverse", sizes: str = "64 256 1024",
         seeds: str = "0 1 2", total_decisions: int = 0, gpu: str = "L4", submit: bool = False):
    jobs = [(a, int(c), int(s), total_decisions)
            for a in critics.split() for c in sizes.split() for s in seeds.split()]
    print(f"{len(jobs)} runs on {gpu}")
    if submit:   # hand every run to Modal and exit; runs no longer depend on this terminal
        train.with_options(gpu=gpu).spawn_map(*zip(*jobs))
        print("submitted; track progress at modal.com/apps, then: modal volume get pace-runs / ./runs")
        return
    # all jobs run in parallel (up to Modal's GPU limit); a failed run is reported, not fatal
    results = train.with_options(gpu=gpu).starmap(jobs, return_exceptions=True)
    failed = []
    for (a, c, s, _), r in zip(jobs, results):
        if isinstance(r, BaseException):
            failed.append(f"{a}_c{c}_s{s}")
            print(f"{a}_c{c}_s{s}: FAILED ({r})")
        else:
            print(r)
    print(f"\n{len(jobs) - len(failed)}/{len(jobs)} ok" + (f"; failed: {' '.join(failed)}" if failed else ""))
