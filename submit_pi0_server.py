from huggingface_hub import HfApi, get_token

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
    flavor="a100-large",
    secrets={"HF_TOKEN": get_token()},
    timeout="2h",
    expose=[8000],
)
print(job.id)
print(getattr(job, "url", None))
print(job.status)
