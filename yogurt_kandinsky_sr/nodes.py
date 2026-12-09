from comfy_api.latest import ComfyExtension, io

from . import sr
from .model_paths import model_choices


KANDINSKY_SR = io.Custom("YOGURT_KANDINSKY_SR")


class KandinskySRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="YogurtKandinskySRModelLoader",
            display_name="Yogurt Kandinsky SR Model Loader",
            category="YogurtNodes/KandinskySR",
            description="Load Kandinsky-ImageSR-2.0 (5B transformer + FLUX.1 VAE) from models/KandinskySR. One checkpoint serves x1 (enhance at the same size), x2 and x4.",
            inputs=[
                io.Combo.Input("model_name", options=model_choices(), tooltip="Folder in models/KandinskySR with the official transformer/ and vae/ subfolders."),
                io.Combo.Input("precision", options=["auto", "bf16", "fp32"], tooltip="Transformer compute precision. auto = bf16 on GPU, fp32 on CPU. Modulation layers and baked tables always stay fp32 as in the checkpoint."),
                io.Boolean.Input("download_if_missing", default=False, optional=True, tooltip="Download only the missing official files (about 8.1 GB) from kandinskylab/Kandinsky-ImageSR-2.0. Disabled: local files only."),
            ],
            outputs=[KANDINSKY_SR.Output(display_name="model"), io.Vae.Output(display_name="vae")],
        )

    @classmethod
    def execute(cls, model_name, precision, download_if_missing=False):
        return io.NodeOutput(*sr.load(model_name, precision, download_if_missing))


class KandinskySRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="YogurtKandinskySRUpscale",
            display_name="Yogurt Kandinsky SR Upscale",
            category="YogurtNodes/KandinskySR",
            description="Prompt-free one-step x1/x2/x4 super-resolution; x1 enhances detail without resizing. Works on 1024px output tiles blended with Hanning windows; small images are edge-padded and cropped back. Supports image batches.",
            inputs=[
                KANDINSKY_SR.Input("model"),
                io.Vae.Input("vae", tooltip="FLUX.1 VAE from the loader, or the same ae.safetensors from Load VAE."),
                io.Image.Input("image"),
                io.Combo.Input("upscale_factor", options=["4", "2", "1"], default="4"),
                io.Int.Input("creativity", default=4, min=0, max=8, tooltip="Calibrated strength. 0 stays closest to the input, 8 invents the most detail. 4 is the official default (x1 t=0.05, x2 t=0.15, x4 t=0.244)."),
                io.Int.Input("tile_batch_size", default=1, min=1, max=64, tooltip="1024px tiles processed together. Higher is faster if VRAM allows; about 0.25 GB extra per tile in bf16."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, model, vae, image, upscale_factor, creativity, tile_batch_size):
        return io.NodeOutput(sr.upscale(model, vae, image, int(upscale_factor), creativity, tile_batch_size))


class KandinskySRExtension(ComfyExtension):
    async def get_node_list(self):
        return [KandinskySRModelLoader, KandinskySRUpscale]
