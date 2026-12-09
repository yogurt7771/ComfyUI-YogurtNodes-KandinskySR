import math

import torch
from torch import nn

import comfy.model_management
from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.kandinsky5.model import FeedForward, OutLayer, SelfAttention, VisualEmbeddings


class BakedBlock(nn.Module):
    """Kandinsky 5 visual block whose zero-text cross-attention is a per-timestep bias and whose modulation is a per-timestep table."""

    def __init__(self, model_dim, ff_dim, head_dim, num_timesteps, operation_settings):
        super().__init__()
        operations, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.visual_modulation_table = nn.Parameter(torch.empty(num_timesteps, 6 * model_dim, device=device, dtype=dtype))
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)
        self.xattn_bias_table = nn.Parameter(torch.empty(num_timesteps, model_dim, device=device, dtype=dtype))

    def forward(self, x, freqs, timestep_index, transformer_options={}):
        # Modulation and residual sums run in fp32 like the reference.
        modulation = comfy.model_management.cast_to(self.visual_modulation_table[timestep_index], device=x.device)
        attention, feed_forward = modulation.float().view(1, 1, -1).chunk(2, dim=-1)
        shift, scale, gate = attention.chunk(3, dim=-1)
        out = torch.addcmul(shift, self.self_attention_norm(x.float()), scale + 1.0).to(x.dtype)
        out = self.self_attention(out, freqs, transformer_options=transformer_options)
        x = torch.addcmul(x.float(), gate, out.float()).to(x.dtype)

        bias = comfy.model_management.cast_to(self.xattn_bias_table[timestep_index], device=x.device)
        x = (x + bias).to(x.dtype)

        shift, scale, gate = feed_forward.chunk(3, dim=-1)
        out = torch.addcmul(shift, self.feed_forward_norm(x.float()), scale + 1.0).to(x.dtype)
        out = self.feed_forward(out)
        return torch.addcmul(x.float(), gate, out.float()).to(x.dtype)


class KandinskyImageSR(nn.Module):
    """Text-free Kandinsky ImageSR 2.0 transformer. Predicts the flow velocity of one latent tile."""

    def __init__(self, in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2), model_dim=2560, ff_dim=10240,
                 num_visual_blocks=50, axes_dims=(32, 48, 48), num_timesteps=26, device=None, dtype=None, operations=None):
        super().__init__()
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        head_dim = sum(axes_dims)
        self.patch_size = tuple(patch_size)
        self.visual_embeddings = VisualEmbeddings(math.prod(patch_size) * in_visual_dim, model_dim, self.patch_size, operation_settings=operation_settings)
        self.visual_transformer_blocks = nn.ModuleList(
            [BakedBlock(model_dim, ff_dim, head_dim, num_timesteps, operation_settings) for _ in range(num_visual_blocks)]
        )
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, self.patch_size, operation_settings=operation_settings)
        self.time_embed_table = nn.Parameter(torch.empty(num_timesteps, time_dim, device=device, dtype=dtype))
        self.rope_embedder = EmbedND(dim=head_dim, theta=10000.0, axes_dim=list(axes_dims))

    def rope(self, height, width, device):
        ids = torch.zeros((height, width, 3), device=device, dtype=torch.float32)
        ids[..., 1] = torch.arange(height, device=device, dtype=torch.float32)[:, None]
        ids[..., 2] = torch.arange(width, device=device, dtype=torch.float32)[None, :]
        return self.rope_embedder(ids.reshape(1, -1, 3)).movedim(1, 2)

    def forward(self, x, timestep_index, transformer_options={}):
        time_embed = comfy.model_management.cast_to(self.time_embed_table[timestep_index], device=x.device).expand(x.shape[0], -1)
        visual = self.visual_embeddings(x.unsqueeze(2))
        shape = visual.shape[:-1]
        freqs = self.rope(shape[2], shape[3], x.device)
        visual = visual.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            visual = block(visual, freqs, timestep_index, transformer_options=transformer_options)
        return self.out_layer(visual.reshape(*shape, -1), time_embed).squeeze(2)
