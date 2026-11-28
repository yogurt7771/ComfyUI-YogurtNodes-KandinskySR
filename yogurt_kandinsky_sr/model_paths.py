import json
import os
from pathlib import Path

import folder_paths
from huggingface_hub import hf_hub_download


OFFICIAL_MODEL = "Kandinsky-ImageSR-2.0"
REPOSITORY = "kandinskylab/Kandinsky-ImageSR-2.0"
TRANSFORMER_INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
FILES = ("transformer/config.json", TRANSFORMER_INDEX, "vae/diffusion_pytorch_model.safetensors")
folder_paths.add_model_folder_path("KandinskySR", os.path.join(folder_paths.models_dir, "KandinskySR"))


def read_json(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def contained_path(root, name):
    root = Path(os.path.abspath(root))
    candidate = Path(os.path.abspath(root / name))
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"Model path must stay within {root}: {name}")
    return candidate


def roots():
    return [Path(p) for p in folder_paths.get_folder_paths("KandinskySR")]


def model_choices():
    names = [OFFICIAL_MODEL]
    for root in roots():
        if root.is_dir():
            names.extend(p.name for p in root.iterdir() if (p / "transformer/config.json").is_file())
    return list(dict.fromkeys(names))


def shard_names(directory):
    return sorted(set(read_json(directory / TRANSFORMER_INDEX)["weight_map"].values()))


def complete(directory):
    return all((directory / name).is_file() for name in FILES) and all((directory / "transformer" / name).is_file() for name in shard_names(directory))


def model_directory(name, download_if_missing=False):
    candidates = [contained_path(root, name) for root in roots()]
    directory = next((p for p in candidates if (p / TRANSFORMER_INDEX).is_file() and complete(p)), None)
    if directory is not None:
        return directory
    if not download_if_missing:
        raise FileNotFoundError(f"{name} is incomplete or missing. Put the official transformer/ and vae/ folders in models/KandinskySR/{name}, or enable download_if_missing.")
    if name != OFFICIAL_MODEL:
        raise ValueError(f"Downloads are only available for {OFFICIAL_MODEL}.")
    directory = candidates[0]
    for filename in FILES:
        if not (directory / filename).is_file():
            hf_hub_download(REPOSITORY, filename, local_dir=str(directory), token=False)
    for shard in shard_names(directory):
        if not (directory / "transformer" / shard).is_file():
            hf_hub_download(REPOSITORY, f"transformer/{shard}", local_dir=str(directory), token=False)
    return directory
