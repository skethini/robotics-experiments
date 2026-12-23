"""Start pi0_base_server.py on an HF Jobs GPU and print its job id and URL.

    python submit_pi0_server.py                                    # pi0-vaseline-fast
    python submit_pi0_server.py --model sumedhakethini/pi0-vaseline-cotrain \
        --stats-dataset sumedhakethini/so101-vaseline-real-sim --timeout 3h
"""

import argparse

from huggingface_hub import HfApi, get_token

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="sumedhakethini/pi0-vaseline-fast")
parser.add_argument("--stats-dataset", default="sumedhakethini/so101-vaseline-pi0",
                    help="Dataset the model was trained on; its action stats unnormalize the output")
parser.add_argument("--timeout", default="1h")
parser.add_argument("--flavor", default="l4x1")
args = parser.parse_args()

api = HfApi()
api.create_repo("sumedhakethini/pi0-base-http", repo_type="model", private=True, exist_ok=True)
api.upload_file(
    path_or_fileobj="pi0_base_server.py",
    path_in_repo="pi0_base_server.py",
    repo_id="sumedhakethini/pi0-base-http",
    repo_type="model",
)
script = """
set -euo pipefail
/lerobot/.venv/bin/python - << 'PY'
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download("sumedhakethini/pi0-base-http", "pi0_base_server.py")
shutil.copy(p, "/tmp/pi0_base_server.py")
print("server script", p)
PY
exec /lerobot/.venv/bin/python /tmp/pi0_base_server.py
"""
job = api.run_job(
    image="huggingface/lerobot-gpu:latest",
    command=["bash", "-lc", script],
    env={"PI0_MODEL_ID": args.model, "PI0_STATS_DATASET": args.stats_dataset},
    flavor=args.flavor,
    secrets={"HF_TOKEN": get_token()},
    timeout=args.timeout,
    expose=[8000],
)
print(job.id)
print(getattr(job, "url", None))
print(job.status.stage)
