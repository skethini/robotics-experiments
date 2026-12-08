"""Fine-tune Pi0 on the real demos mixed with scripted sim demos (sim/real co-training).

Same recipe as submit_pi0_fast.py (H200, expert-only, bfloat16, 20k steps from pi0_base), so
the two checkpoints can be compared directly. The only change is the dataset: the real demos
plus sim demos labelled with their own task prompt (see so101_sim/generate.py).

    python submit_pi0_cotrain.py --upload outputs/vaseline_real_sim   # push the mix (private), then train
    python submit_pi0_cotrain.py                                      # train on an already uploaded mix
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, get_token

DATASET = "sumedhakethini/so101-vaseline-real-sim"
MODEL = "sumedhakethini/pi0-vaseline-cotrain"

parser = argparse.ArgumentParser()
parser.add_argument("--upload", type=Path, default=None, help="Local mixed dataset to push to DATASET first")
args = parser.parse_args()

api = HfApi()
if args.upload is not None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    LeRobotDataset(DATASET, root=args.upload).push_to_hub(private=True)
    print(f"uploaded {args.upload} to {DATASET} (private)")

script = rf"""
set -euo pipefail
/lerobot/.venv/bin/python - << 'PY'
from pathlib import Path
paths = [p for p in Path("/lerobot").rglob("modeling_pi0.py") if "policies/pi0" in str(p)]
if not paths:
    raise SystemExit("lerobot policies/pi0/modeling_pi0.py not found")
path = paths[0]
text = path.read_text()
old = 'return not self.training and self.precision == torch.bfloat16 and image.device.type == "cuda"'
new = 'return self.precision == torch.bfloat16 and image.device.type == "cuda"'
if old not in text:
    print(f"vision autocast line not in {{path}}; leaving the file unchanged")
else:
    path.write_text(text.replace(old, new, 1))
    print(f"patched {{path}}")
PY
exec lerobot-train \
  --dataset.repo_id={DATASET} \
  --dataset.image_transforms.enable=true \
  --rename_map='{{"observation.images.front":"observation.images.base_0_rgb"}}' \
  --policy.path=lerobot/pi0_base \
  --policy.repo_id={MODEL} \
  --policy.private=true \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=true \
  --batch_size=16 \
  --steps=20000 \
  --save_freq=5000 \
  --output_dir=outputs/train/pi0_vaseline_cotrain \
  --job.target=local
"""

job = api.run_job(
    image="huggingface/lerobot-gpu:latest",
    command=["bash", "-lc", script],
    flavor="h200",
    secrets={"HF_TOKEN": get_token()},
    timeout="8h",
    labels={"lerobot": "true"},
)
print(job.id)
print(job.url)
print(job.status.stage)
