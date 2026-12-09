import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils

from .model import KandinskyImageSR
from .model_paths import TRANSFORMER, model_directory, read_json


# Official calibrated one-step flow times per creativity level; level 4 is the default.
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
LATENT_SCALE = 0.3611  # FLUX VAE scaling factor; the model was trained without the shift factor.
OVERLAP = 0.25
CONFIG_KEYS = ("in_visual_dim", "out_visual_dim", "time_dim", "patch_size", "model_dim", "ff_dim", "num_visual_blocks", "axes_dims")


@dataclass
class KandinskySRModel:
    patcher: object
    dtype: torch.dtype
    timesteps: list
    tile_size: int


def compute_dtype(choice, device):
    if choice == "auto":
        return torch.bfloat16 if device.type != "cpu" and mm.supports_dtype(device, torch.bfloat16) else torch.float32
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[choice]
    if not mm.supports_dtype(device, dtype):
        raise ValueError(f"{device} does not support {choice}; select auto or fp32.")
    return dtype


def load(model_name, precision="auto", download_if_missing=False):
    directory = model_directory(model_name, download_if_missing)
    config = read_json(directory / "transformer/config.json")
    if not config.get("baked_visual_modulation"):
        raise ValueError(f"{directory} holds the checkpoint from before 2026-11-28. Replace its transformer/ folder with the current single-file checkpoint.")
    device = mm.get_torch_device()
    dtype = compute_dtype(precision, device)
    state = comfy.utils.load_torch_file(str(directory / TRANSFORMER), safe_load=True)
    # Baked tables keep their stored precision (fp32, bf16 for the modulation table) or better; bf16 weights follow the compute dtype.
    state = {key: value.to(torch.promote_types(value.dtype, dtype)) for key, value in state.items()}
    model = KandinskyImageSR(**{key: config[key] for key in CONFIG_KEYS}, num_timesteps=len(config["baked_timesteps"]),
                             device="meta", dtype=dtype, operations=comfy.ops.manual_cast)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    mm.archive_model_dtypes(model)
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device())

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(directory / "vae/diffusion_pytorch_model.safetensors"), safe_load=True))
    vae.throw_exception_if_invalid()
    return KandinskySRModel(patcher, dtype, [float(t) for t in config["baked_timesteps"]], config["baked_latent_size"] * 8), vae


def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def blend_window(size, top, bottom, left, right):
    """Hanning window that stays flat towards image borders, so edges are not faded out."""
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size) / size)
    wx = wy.clone()
    if top:
        wy[:size // 2] = 1.0
    if bottom:
        wy[size // 2:] = 1.0
    if left:
        wx[:size // 2] = 1.0
    if right:
        wx[size // 2:] = 1.0
    return wy[:, None] * wx[None, :]


def model_memory(handle, count):
    # Measured transformer activations on an RTX 4090: 0.23 GB per 1024px bf16 tile.
    return count * (256 if handle.dtype == torch.bfloat16 else 512) * 1024 * 1024


def upscale(handle, vae, image, upscale_factor=4, creativity=4, tile_batch_size=1):
    timestep = CREATIVITY_TIMESTEPS[upscale_factor][creativity]
    if timestep not in handle.timesteps:
        raise ValueError(f"This checkpoint has no baked timestep {timestep}; available: {handle.timesteps}")
    timestep_index = handle.timesteps.index(timestep)
    tile = handle.tile_size
    lq_tile = tile // upscale_factor
    stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
    height, width = image.shape[1:3]
    pad_h, pad_w = max(0, lq_tile - height), max(0, lq_tile - width)
    tops = tile_positions(height + pad_h, lq_tile, stride)
    lefts = tile_positions(width + pad_w, lq_tile, stride)
    cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
    chunks = [cells[i:i + tile_batch_size] for i in range(0, len(cells), tile_batch_size)]
    patcher = handle.patcher
    device = patcher.load_device
    progress = comfy.utils.ProgressBar(image.shape[0] * len(cells))
    results = []
    for image_index in range(image.shape[0]):
        pixels = image[image_index:image_index + 1].movedim(-1, 1).to(device=device, dtype=torch.float32)
        pixels = F.pad(pixels, (0, pad_w, 0, pad_h), mode="replicate")

        latents = []
        for chunk in chunks:
            mm.throw_exception_if_processing_interrupted()
            tiles = torch.cat([pixels[:, :, tops[r]:tops[r] + lq_tile, lefts[c]:lefts[c] + lq_tile] for r, c in chunk])
            if upscale_factor != 1:
                tiles = F.interpolate(tiles, size=(tile, tile), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            latents.append(vae.encode(tiles.movedim(1, -1)).float() * LATENT_SCALE)

        for index, lq in enumerate(latents):
            mm.throw_exception_if_processing_interrupted()
            mm.load_models_gpu([patcher], memory_required=model_memory(handle, lq.shape[0]))
            lq = lq.to(device)
            velocity = patcher.model(lq.to(handle.dtype), timestep_index, transformer_options=patcher.model_options.get("transformer_options", {}).copy())
            latents[index] = (lq - timestep * velocity.float()) / LATENT_SCALE
            progress.update(lq.shape[0])

        output = torch.zeros(1, 3, (height + pad_h) * upscale_factor, (width + pad_w) * upscale_factor)
        weights = torch.zeros(1, 1, *output.shape[-2:])
        for chunk, latent in zip(chunks, latents):
            mm.throw_exception_if_processing_interrupted()
            decoded = vae.decode(latent).movedim(-1, 1).float().cpu()
            for (row, col), prediction in zip(chunk, decoded):
                window = blend_window(tile, row == 0, row == len(tops) - 1, col == 0, col == len(lefts) - 1)
                top, left = tops[row] * upscale_factor, lefts[col] * upscale_factor
                output[0, :, top:top + tile, left:left + tile] += prediction * window
                weights[0, :, top:top + tile, left:left + tile] += window
        output = (output / weights.clamp_min(1e-6))[0, :, :height * upscale_factor, :width * upscale_factor]
        results.append(output.movedim(0, -1))
    return torch.stack(results)
