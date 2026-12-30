import json
from pathlib import Path
from safetensors import safe_open
import torch
from src.config import MODEL_DIR
from src.quantize import is_matrix, quantize_weight

# projections that read the same input are joined into one matrix, keyed here by their first part
MERGED = {"q_proj": ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
          "gate_proj": ("gate_up_proj", ("gate_proj", "up_proj"))}


def weight_files(path):
    """The safetensors files of a model folder, or the one file given."""
    path = Path(path)
    if path.is_file():
        return [path]
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return [path / name for name in sorted(names)]
    return [path / "model.safetensors"]


def load_weights(path=MODEL_DIR, device="cpu", quantize=False):
    """Loads as FP32, or straight to INT8 one matrix at a time, so the FP32 model never has to fit in memory."""
    source = {}
    for file in weight_files(path):
        f = safe_open(file, framework="pt")
        source.update((key, f) for key in f.keys())

    names = merged_names(source)
    weights = {}
    # the embedding and output layer need the most room to quantize, so do them while memory is still free
    for name in sorted(names, key=lambda n: ".layers." in n):
        parts = names[name]
        w = join([source[p].get_tensor(p).to(device=device, dtype=torch.float32) for p in parts])
        weights[name] = quantize_weight(w) if quantize and is_matrix(name) else w
    return weights


def merged_names(keys):
    """Maps each weight the engine uses to the weights in the file that make it up."""
    names = {}
    joined = {part for _, parts in MERGED.values() for part in parts[1:]}
    for key in keys:
        module = key.split(".")[-2]
        if module in MERGED:
            merged, parts = MERGED[module]
            names[key.replace(module, merged)] = [key.replace(module, p) for p in parts]
        elif module not in joined:
            names[key] = [key]
    return names


def join(parts):
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def merge_projections(weights):
    return {name: join([weights.pop(p) for p in parts]) for name, parts in merged_names(weights).items()}


if __name__ == "__main__":
    for key, value in load_weights().items():
        print(key, value.shape)
