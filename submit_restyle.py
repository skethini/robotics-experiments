"""Restyle simulated demos on a Runpod H100 with Cosmos3-Nano-Sim-Transfer.

    python submit_restyle.py JOB_DIR --branch restyle-test            # uploads JOB_DIR, prints the pod request
    python submit_restyle.py JOB_DIR --branch restyle-test --pod-json # the pod request as JSON

JOB_DIR holds episode_*/ folders from so101_sim/restyle_prep.py, plus prompts.json and client.py.
It goes to that branch of the private dataset; the pod restyles every clip and puts the results in
results/ on the same branch, then deletes itself. The pod is stopped after --hours whatever happens.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HUB_DATASET = "sumedhakethini/so101-vaseline-tape"
IMAGE = "vllm/vllm-omni:cosmos3"
OVERRIDES = {"0": {"enforce_eager": False, "diffusion_compile_granularity": "regional", "diffusion_compile_dynamic": True,
                   "vae_fast_path": "channels_last", "vae_encode_fast_path": "channels_last",
                   "model_config": {"guardrails": False, "use_cuda_graphs": True, "overlap_vae_decode": True,
                                    "clean_commit_mode": "framewise"}}}


def script(branch: str) -> str:
    upload = (f"python3 -c \"from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='/data/results', "
              f"path_in_repo='results', repo_id='{HUB_DATASET}', repo_type='dataset', revision='{branch}')\"")
    return f"""set -x
mkdir -p /data/results
python3 -c "from huggingface_hub import snapshot_download as s; s('{HUB_DATASET}', repo_type='dataset', revision='{branch}', local_dir='/data/job', allow_patterns=['job/**'])"
finish() {{ cp /tmp/serve.log /data/results/ 2>/dev/null; nvidia-smi > /data/results/nvidia-smi.txt; {upload}; }}
trap finish EXIT
cd /app/vllm-omni
serve() {{
  VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 vllm serve nvidia/Cosmos3-Nano-Sim-Transfer --revision main \\
    --omni --model-class-name Cosmos3NanoSimTransferPipeline \\
    --deploy-config vllm_omni/deploy/cosmos3_nano_sim_transfer.yaml "$@" \\
    --host 127.0.0.1 --port 8000 --init-timeout 1800 >> /tmp/serve.log 2>&1 &
  pid=$!
  for i in $(seq 360); do
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && return 0
    kill -0 $pid 2>/dev/null || return 1
    sleep 5
  done
  return 1
}}
start=$(date +%s)
serve --stage-overrides '{json.dumps(OVERRIDES)}' || {{
  echo "=== retrying with --no-guardrails ===" >> /tmp/serve.log
  overrides='{json.dumps({"0": {**OVERRIDES["0"], "model_config": {k: v for k, v in OVERRIDES["0"]["model_config"].items() if k != "guardrails"}}})}'
  serve --no-guardrails --stage-overrides "$overrides" || exit 1
}}
echo "server up after $(( $(date +%s) - start )) s" | tee /data/results/startup.txt
python3 /data/job/job/client.py /data/job/job /data/results
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=Path)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--pod-json", action="store_true")
    args = parser.parse_args()
    pod = {
        "name": f"restyle-{args.branch}",
        "image": IMAGE,
        "cloud": "SECURE",
        "gpu": {"id": "NVIDIA H100 80GB HBM3", "count": 1, "minCudaVersion": "12.8"},
        "disk": 150,
        "env": {"HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }}"},
        "entrypoint": ["bash", "-lc"],
        "cmd": [script(args.branch)],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat(timespec="seconds"),
    }
    if args.pod_json:
        print(json.dumps(pod, indent=2))
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_branch(HUB_DATASET, branch=args.branch, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=args.job, path_in_repo="job", repo_id=HUB_DATASET, repo_type="dataset", revision=args.branch,
                      allow_patterns=["episode_*/*.mp4", "episode_*/meta.json", "prompts.json", "client.py"])
    print(f"uploaded {args.job} -> {HUB_DATASET}, branch {args.branch}, job/")


if __name__ == "__main__":
    main()
