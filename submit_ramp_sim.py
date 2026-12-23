"""Generate a large set of simulated ramp demos on a Runpod GPU and store it on a branch of the demo repo.

    python submit_ramp_sim.py --episodes 1000             # only print the plan
    python submit_ramp_sim.py --episodes 1000 --upload    # put the simulator code on the Hub (private)
    python submit_ramp_sim.py --episodes 1000 --pod-json  # print the create-pod request; rents nothing

The demos land on branch sim-<episodes> of the private demo repo, ready for
"submit_act.py --branch sim-<episodes>". The pod deletes itself when done and is stopped after --hours
regardless. Its log is uploaded to the same branch.
"""

import argparse
import io
import json
import tarfile
from datetime import datetime, timedelta, timezone

from submit_act import HERE, HUB_DATASET, IMAGE, LEROBOT

CODE_BRANCH = "sim-code"
MUJOCO = "4.1.0"  # the version the simulator was tuned with


def bundle() -> bytes:
    """The simulator and camera packages, without caches."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for folder in ("so101_sim", "so101_camera"):
            tar.add(HERE / folder, arcname=folder, filter=lambda f: None if "__pycache__" in f.name else f)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--wide", action="store_true", help="More varied demos with recoveries; branch sim-wide-<episodes>")
    parser.add_argument("--human", type=float, default=0.0, help="Share tried as varied human demos")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--pod-json", action="store_true")
    args = parser.parse_args()
    branch = f"sim-{'wide-' if args.wide else ''}{args.episodes}"
    options = f"{'--wide ' if args.wide else ''}--human {args.human}"

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        if not api.repo_info(HUB_DATASET, repo_type="dataset").private:
            raise SystemExit(f"{HUB_DATASET} is public; not uploading")
        for name in (CODE_BRANCH, branch):
            api.create_branch(HUB_DATASET, branch=name, repo_type="dataset", exist_ok=True)
        api.upload_file(path_or_fileobj=bundle(), path_in_repo="sim_code.tar.gz", repo_id=HUB_DATASET,
                        repo_type="dataset", revision=CODE_BRANCH)
        print(f"Simulator code is on branch {CODE_BRANCH} of {HUB_DATASET}; demos will go to branch {branch}.")
        return

    share, extra = divmod(args.episodes, args.workers)
    counts = " ".join(str(share + (i < extra)) for i in range(args.workers))
    script = f"""set -uo pipefail
PY=/lerobot/.venv/bin/python
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make_demos() {{
  uv pip install --python $PY 'lerobot[training]=={LEROBOT}' mujoco=={MUJOCO} scipy || return 1
  mkdir -p /tmp/sim/parts && cd /tmp/sim || return 1
  $PY -c "from huggingface_hub import hf_hub_download as d; d('{HUB_DATASET}', 'sim_code.tar.gz', repo_type='dataset', revision='{CODE_BRANCH}', local_dir='.')" || return 1
  tar xzf sim_code.tar.gz || return 1
  i=0; pids=""
  for n in {counts}; do
    $PY -m so101_sim.ramp_generate --episodes $n --seed $(({args.seed} + i * 10000)) {options} --out parts/p$(printf %02d $i) > parts/p$i.log 2>&1 &
    pids="$pids $!"; i=$((i+1))
  done
  ok=0; for p in $pids; do wait $p || ok=1; done
  tail -qn 2 parts/*.log
  [ $ok = 0 ] || return 1
  $PY -m so101_sim.ramp_generate --merge parts/p?? --out merged || return 1
  for try in 1 2 3; do
    $PY -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='merged', repo_id='{HUB_DATASET}', repo_type='dataset', revision='{branch}', delete_patterns=['data/**','videos/**','meta/**'])" && return 0
    sleep 30
  done
  return 1
}}
make_demos 2>&1 | tee /tmp/generate.log
status=$?
$PY -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='/tmp/generate.log', path_in_repo='generate.log', repo_id='{HUB_DATASET}', repo_type='dataset', revision='{branch}')"
exit $status
"""
    pod = {
        "name": f"ramp-{branch}",
        "image": IMAGE,
        "cloud": "SECURE",
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "13.0",
                "minVcpuCountPerGpu": 16, "minRamPerGpu": 40},
        "disk": 80,
        "env": {"HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }}"},
        "entrypoint": ["bash", "-lc"],
        "cmd": [script],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat(timespec="seconds"),
    }
    if args.pod_json:
        print(json.dumps(pod, indent=2))
    else:
        print(f"{args.episodes} demos, {args.workers} processes, stopped after {args.hours:g} h -> {HUB_DATASET}, branch {branch}\nNothing uploaded or rented.")


if __name__ == "__main__":
    main()
