"""Upload P2 gist checkpoints to a PRIVATE HF model repo under nityanandmathur."""
import os, sys, glob
sys.path.insert(0, "/root/gistKV")
for line in open("/root/gistKV/.env"):
    if line.startswith("HF_TOKEN"): os.environ["HF_TOKEN"] = line.split("=",1)[1].strip().strip('"')
from huggingface_hub import HfApi, create_repo
REPO = "nityanandmathur/gistkv-checkpoints"
api = HfApi(token=os.environ["HF_TOKEN"])
create_repo(REPO, repo_type="model", private=True, exist_ok=True, token=os.environ["HF_TOKEN"])
DATA = "/root/gistKV/gistkv/data/p2"
files = sys.argv[1:] or sorted(glob.glob(f"{DATA}/gist_*.pt"))
for f in files:
    name = os.path.basename(f)
    api.upload_file(path_or_fileobj=f, path_in_repo=f"p2/{name}", repo_id=REPO, repo_type="model")
    print(f"uploaded {name}", flush=True)
print(f"-> https://huggingface.co/{REPO} (private)", flush=True)
