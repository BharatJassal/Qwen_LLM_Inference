import argparse
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("size", nargs="?", default="0.5B", help="size of the Qwen2.5 Instruct model, like 1.5B")
size = parser.parse_args().size.upper()

name = f"Qwen2.5-{size}-Instruct"
folder = "model" if size == "0.5B" else f"models/{name}"
snapshot_download(repo_id=f"Qwen/{name}", local_dir=folder, allow_patterns=["*.safetensors", "*.json", "tokenizer*"])
if folder != "model":
    print(f"Saved to {folder}. Set MODEL_DIR={folder} to use it.")
