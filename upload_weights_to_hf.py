"""Uploads the trained weights (.pth files) to a free Hugging Face MODEL repo.
The Streamlit app downloads them from there, so the GitHub repo stays small.

Before running:  pip install huggingface_hub
Run:             python upload_weights_to_hf.py "D:\\path\\to\\folder\\with\\the\\pth\\files"
(without a path it looks in a folder called weights/ next to this file)
"""
import getpass
import os
import sys

from huggingface_hub import HfApi

REPO_ID = "imnawab/surfaceguard-weights"          # your Hugging Face username / name of the model repo

HERE = os.path.dirname(os.path.abspath(__file__))
weight_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "weights")


def stop(message):
    print("\nSTOP:", message)
    sys.exit(1)


if not os.path.isdir(weight_dir):
    stop("folder not found: " + weight_dir)
files = [f for f in os.listdir(weight_dir) if f.endswith(".pth")]
if not files:
    stop("no .pth files in " + weight_dir)
print("will upload:", files)

token = os.environ.get("HF_TOKEN") or getpass.getpass("Paste your Hugging Face WRITE token (it stays hidden): ")
api = HfApi(token=token)
try:
    me = api.whoami()["name"]
except Exception:
    stop("the token was rejected. Create a token with Write access at huggingface.co/settings/tokens")
if me != REPO_ID.split("/")[0]:
    stop("the token belongs to '%s' but REPO_ID starts with '%s'. Fix REPO_ID at the top of this file."
         % (me, REPO_ID.split("/")[0]))

api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
print("Uploading (about 200 MB, this can take a few minutes) ...")
api.upload_folder(folder_path=weight_dir, repo_id=REPO_ID, repo_type="model", allow_patterns=["*.pth"],
                  commit_message="Add SurfaceGuard weights")
print("\nDone: https://huggingface.co/" + REPO_ID)
