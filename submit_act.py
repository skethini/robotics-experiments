"""Train ACT on the Vaseline-on-tape demos (teleop or simulated) on a Runpod RTX 4090.

    python submit_act.py                    # only print the plan: no upload, nothing rented
    python submit_act.py --local-steps 12   # a few steps on this machine, as a check
    python submit_act.py --upload           # put the demos and an empty model repo on the Hub (private)
    python submit_act.py --pod-json         # print the create-pod request; printing it rents nothing

--vision scratch    nothing pretrained, so the policy has only seen these demos (teleoperation row)
--vision imagenet   same policy, but the ResNet starts from ImageNet photos (adds internet data)

--branch sim-50 --data outputs/ramp_sim_50   with --upload: put another dataset on its own branch
--branch sim-50                               with --pod-json: train on that branch

--branch sim-wide-2000 --with-teleop 0.4      with --pod-json: train on that branch mixed with the 50 teleop
                                              demos, which make up 40% of what the model sees

A branch's demos live on that branch of the demo repo and its model on the same branch of the model
repo, so the teleop demos and model on "main" are never touched, and the pod's token, which can only
reach these repos, still works.

The pod deletes itself when training exits, whether or not it worked, and is stopped after --hours
regardless. Checkpoints and the log go to the model repo. It reads the Hugging Face token from the
Runpod secret "hf_token"; the token never appears here.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).parent
DATASET = "local/so101-vaseline-tape"
ROOT = Path.home() / ".cache/huggingface/lerobot/local/so101-vaseline-tape"
HUB_USER = "sumedhakethini"
HUB_DATASET = f"{HUB_USER}/so101-vaseline-tape"
# The image is newer than the LeRobot on this machine, so the pod swaps in this exact version: the one
# the demos were recorded with and the robot will load the checkpoint with.
LEROBOT = "0.7.0"
# Pinned so every ACT run in the comparison trains with the same code.
IMAGE = "huggingface/lerobot-gpu@sha256:9893978b8a4bafd35590013eac629b3174e2bf9c0793e8e63ad4cf47140c2f5e"


# Runs beside training for a branch: copies each finished checkpoint to the model repo's branch.
UPLOADER = """import os, sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, branch = sys.argv[1:3]
last, sent = Path("/tmp/act_run/checkpoints/last"), None
while True:
    stop = Path("/tmp/training_done").exists()
    now = os.path.realpath(last) if last.exists() else None
    if now and now != sent:
        try:
            HfApi().upload_folder(folder_path=now + "/pretrained_model", repo_id=repo, revision=branch, commit_message="step " + Path(now).name)
            sent = now
        except Exception as error:
            print("checkpoint upload failed, will retry:", error, flush=True)
            if stop:
                time.sleep(30)
                continue
    if stop:
        break
    time.sleep(30)
Path("/tmp/upload_done").touch()
"""


def train_args(args: argparse.Namespace) -> list[str]:
    scratch = args.vision == "scratch"
    return [
        "--policy.type=act",
        f"--policy.pretrained_backbone_weights={'null' if scratch else 'ResNet18_Weights.IMAGENET1K_V1'}",
        # ACT's 1e-5 is meant for nudging a pretrained backbone; from scratch it needs to move further.
        f"--policy.optimizer_lr_backbone={'1e-4' if scratch else '1e-5'}",
        # Pixel normalization: the demos' own statistics, or the ones ImageNet weights expect.
        f"--dataset.use_imagenet_stats={'false' if scratch else 'true'}",
        "--dataset.image_transforms.enable=true",
        # On a rented machine's CPU these changes starve the GPU; the GPU makes the same ones.
        f"--dataset.image_transforms.backend={'dataloader' if args.local_steps else 'gpu'}",
        # A local check uses fewer images at once: 8 pairs do not fit in a 16 GB Mac.
        f"--batch_size={2 if args.local_steps else 8}",
        "--seed=1000",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vision", choices=("scratch", "imagenet"), default="scratch")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--hours", type=float, default=12, help="Hard stop for the pod, finished or not")
    parser.add_argument("--name", help="Model name on the Hub; default act-vaseline-tape-<vision>")
    parser.add_argument("--branch", help="Train on this branch of the demo repo instead of the teleop demos")
    parser.add_argument("--data", type=Path, help="With --upload --branch: the local dataset to put there")
    parser.add_argument("--with-teleop", type=float, metavar="SHARE", help="Mix the teleop demos into --branch, as this share of training")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-steps", type=int, help="Train this many steps here instead, as a check")
    mode.add_argument("--upload", action="store_true", help="Upload the demos and create the model repo, both private")
    mode.add_argument("--pod-json", action="store_true", help="Print the Runpod create-pod request body")
    args = parser.parse_args()
    env = {"ACT_SCRATCH_VISION": "1" if args.vision == "scratch" else "0"}
    if args.with_teleop:
        if not (args.branch or args.local_steps) or not 0 < args.with_teleop < 1:
            parser.error("--with-teleop needs --branch and a share between 0 and 1")
        env |= {"ACT_FIRST_EPISODES": "50", "ACT_FIRST_SHARE": str(args.with_teleop)}
    model_branch = f"teleop-{args.branch}" if args.with_teleop else args.branch

    if args.local_steps:
        command = [
            sys.executable, str(HERE / "act_train.py"),
            f"--dataset.repo_id={DATASET}", f"--dataset.root={args.data or ROOT}", *train_args(args),
            "--policy.push_to_hub=false", f"--steps={args.local_steps}", "--log_freq=1", "--num_workers=2",
            f"--output_dir={HERE / 'outputs/train' / f'act_check_{args.vision}_{os.getpid()}'}",
        ]
        raise SystemExit(subprocess.run(command, env={**os.environ, **env}).returncode)

    model = f"{HUB_USER}/{args.name or f'act-vaseline-tape-{args.vision}'}"
    train = [
        f"--dataset.repo_id={HUB_DATASET}", *train_args(args),
        f"--policy.repo_id={model}", "--policy.private=true", "--policy.push_to_hub=true",
        f"--steps={args.steps}", "--save_freq=20000", "--save_checkpoint_to_hub=true", "--num_workers=14",
        "--output_dir=/tmp/act_run", "--job.target=local",
    ]

    if args.branch:
        train = [
            f"--dataset.repo_id={HUB_DATASET}", "--dataset.root=/tmp/demos", *train_args(args),
            "--policy.push_to_hub=false", f"--steps={args.steps}", "--save_freq=20000", "--num_workers=14",
            "--output_dir=/tmp/act_run", "--job.target=local",
        ]

    if args.upload and args.branch:
        from huggingface_hub import HfApi

        api = HfApi()
        if args.with_teleop:  # both sets of demos are already on the Hub; the model only needs its branch
            if not api.repo_info(model).private:
                raise SystemExit(f"{model} is public; not using it")
            api.create_branch(model, branch=model_branch, exist_ok=True)
            print(f"Created branch {model_branch} of {model}.")
            return
        if not args.data:
            parser.error("--upload --branch needs --data")
        for repo, kind in ((HUB_DATASET, "dataset"), (model, "model")):
            if not api.repo_info(repo, repo_type=kind).private:
                raise SystemExit(f"{repo} is public; not uploading")
            api.create_branch(repo, branch=args.branch, repo_type=kind, exist_ok=True)
        api.upload_folder(folder_path=args.data, repo_id=HUB_DATASET, repo_type="dataset", revision=args.branch,
                          delete_patterns=["data/**", "videos/**", "meta/**"])
        print(f"Uploaded {args.data} to branch {args.branch} of {HUB_DATASET}; the model will go to {model}, same branch.")
        return

    if args.upload:
        from huggingface_hub import HfApi
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        LeRobotDataset(HUB_DATASET, root=ROOT).push_to_hub(private=True)
        # Created here so the pod's token only needs access to these two repos.
        HfApi().create_repo(model, private=True, exist_ok=True)
        print(f"Uploaded {HUB_DATASET} and created {model}, both private.")
        return

    # The log is uploaded even when training fails: the pod and its own logs are gone after that.
    revision = model_branch or "main"
    fetch = train_with = wait_upload = ""
    if args.branch:
        fetch = f"""/lerobot/.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('{HUB_DATASET}', repo_type='dataset', revision='{args.branch}', local_dir='/tmp/demos')" &&
  """
        if args.with_teleop:  # teleop goes first: the sampler counts on it
            fetch = f"""/lerobot/.venv/bin/python -c "
from huggingface_hub import snapshot_download as d
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset as L
d('{HUB_DATASET}', repo_type='dataset', revision='main', local_dir='/tmp/real')
d('{HUB_DATASET}', repo_type='dataset', revision='{args.branch}', local_dir='/tmp/sim')
real, sim = L('local/real', root='/tmp/real'), L('local/sim', root='/tmp/sim')
assert real.num_episodes == 50, real.num_episodes
m = merge_datasets([real, sim], output_repo_id='local/mix', output_dir='/tmp/demos', concatenate_videos=False)  # their time bases differ
print('mix:', m.num_episodes, 'episodes,', m.num_frames, 'frames')
" && rm -rf /tmp/real /tmp/sim &&
  """
        train_with = f"""(/lerobot/.venv/bin/python /tmp/uploader.py {model} {model_branch} > /tmp/upload.log 2>&1 &) &&
  """
        # A flag file, not pgrep: this whole script is on bash's command line, so pgrep would find itself.
        wait_upload = "for i in $(seq 60); do [ -e /tmp/upload_done ] && break; sleep 10; done\n"
    script = f"""set -uo pipefail
cat > /tmp/act_train.py << 'PY'
{(HERE / 'act_train.py').read_text()}PY
cat > /tmp/uploader.py << 'PY'
{UPLOADER}PY
{{
  uv pip install --python /lerobot/.venv/bin/python 'lerobot[training]=={LEROBOT}' &&
  {fetch}{train_with}/lerobot/.venv/bin/python /tmp/act_train.py {shlex.join(train)}
}} 2>&1 | tee /tmp/train.log
status=$?
touch /tmp/training_done
{wait_upload}/lerobot/.venv/bin/python - << 'PY'
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="/tmp/train.log", path_in_repo="train.log", repo_id="{model}", revision="{revision}")
PY
exit $status
"""
    pod = {
        "name": f"act-vaseline-tape-{model_branch or args.vision}",
        "image": IMAGE,
        "cloud": "SECURE",
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "13.0",
                "minVcpuCountPerGpu": 16, "minRamPerGpu": 32},
        "disk": 120 if args.with_teleop else 40,
        "env": {**env, "HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }}"},
        "entrypoint": ["bash", "-lc"],
        "cmd": [script],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat(timespec="seconds"),
    }
    if args.pod_json:
        print(json.dumps(pod, indent=2))
        return
    print(f"ACT, vision from {args.vision}, {args.steps} steps on a Runpod RTX 4090, stopped after {args.hours:g} h")
    print(f"demos: {args.data or ROOT} -> {HUB_DATASET}, branch {revision} (private)\nmodel: {model} (private)\n" + "\n".join(train))
    print("\nNothing uploaded or rented.")


if __name__ == "__main__":
    main()
