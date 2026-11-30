"""Restart the Pi0 fine-tune on an H200 without the two slow paths.

The stock trainer recomputes the whole network every step (gradient
checkpointing) and runs the vision tower in float32 while training. This job
turns checkpointing off and enables the same bfloat16 vision autocast the
model already uses at inference.
"""

from huggingface_hub import HfApi, get_token

api = HfApi()

script = r"""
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
    print(f"vision autocast line not in {path}; leaving the file unchanged")
else:
    path.write_text(text.replace(old, new, 1))
    print(f"patched {path}")
PY
exec lerobot-train \
  --dataset.repo_id=sumedhakethini/so101-vaseline-pi0 \
  --dataset.image_transforms.enable=true \
  --rename_map='{"observation.images.front":"observation.images.base_0_rgb"}' \
  --policy.path=lerobot/pi0_base \
  --policy.repo_id=sumedhakethini/pi0-vaseline-fast \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=true \
  --batch_size=16 \
  --steps=20000 \
  --save_freq=5000 \
  --output_dir=outputs/train/pi0_vaseline_ft_fast \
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
