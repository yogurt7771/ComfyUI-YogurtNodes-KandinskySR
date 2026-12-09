# ComfyUI-YogurtNodes-KandinskySR

使用 ComfyUI 原生 Kandinsky 5 模块、优化注意力与显存管理运行 [Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) 图像超分。无需安装官方 `kandinsky_image_sr` 包或升级 Diffusers，不修改 `sys.path`；ComfyUI 自身原有依赖仍需正常安装。

## 节点

| 节点 | 用途与输出 |
| --- | --- |
| Yogurt Kandinsky SR Model Loader | 加载 5B transformer 与 FLUX.1 VAE，输出 `YOGURT_KANDINSKY_SR` 和标准 `VAE` |
| Yogurt Kandinsky SR Upscale | x2 / x4 超分，x1 原尺寸增强，输入输出均为 `IMAGE`，支持图片批次 |

模型无需提示词，单步推理，无需 KSampler。一份权重同时支持 x1、x2 和 x4。需要官方 2026-11-28 及以后的权重：加入了 x1，并把每个时间步的调制参数预先算好存进权重，transformer 是单个约 7.9 GB 的文件。之前的 3 分片权重不再支持，换成新权重即可。

## 安装

将本目录放入 `ComfyUI/custom_nodes/`，在 **ComfyUI 使用的 Python 环境** 安装 `requirements.txt` 后重启。额外依赖仅为模型下载用的 `huggingface_hub`。

## 模型目录与下载

加载器的 `download_if_missing` 默认 `false`，禁止隐式下载。设为 `true` 时仅补齐 `kandinskylab/Kandinsky-ImageSR-2.0` 缺失的推理文件（约 8.1 GB），直接保存到 ComfyUI 模型目录，不使用 Hugging Face 全局缓存。也可手动下载官方仓库，保持原目录结构：

```text
ComfyUI/models/KandinskySR/
└── Kandinsky-ImageSR-2.0/
    ├── transformer/
    │   ├── config.json
    │   └── diffusion_pytorch_model.safetensors
    └── vae/
        └── diffusion_pytorch_model.safetensors
```

`KandinskySR` 注册为模型目录根，可在 `extra_model_paths.yaml` 指向外置位置，也可用目录联接复用已有的官方下载目录。

## 参数

- `precision`：`auto` 在 GPU 上用 bf16（官方推理精度），CPU 上用 fp32。调制层和预烘焙表按权重保持 fp32。
- `upscale_factor`：`4`、`2` 或 `1`。`1` 不改尺寸，只补细节、去压缩痕迹。
- `creativity`：0–8 档，官方标定的单步流时间。4 为默认（x1 `t=0.05`，x2 `t=0.15`，x4 `t=0.244`）；数值越小越贴近输入，越大补出越多细节。模型只烘焙了这些时间点，不支持任意 `t`。
- `tile_batch_size`：同时处理的 1024px 输出块数。bf16 下每块约多占 0.25 GB 显存；RTX 4090 上设为 2 时 transformer 吞吐约提升 1.4 倍。

RTX 4090、bf16、默认参数实测（2026-12-09，新权重）：563×622 输入 x1、x2、x4 显存峰值约 9.7 GB（权重 7.4 GiB；旧权重的 fp32 调制层已换成预算好的 bf16 表）。与官方 `kandinsky_image_sr` 管线逐像素对比，x1 / x2 / x4 的 PSNR 为 50.2 / 48.7 / 45.7 dB。

输出按 1024px 分块，块间重叠 25%，用边界感知的 Hanning 窗融合；小于一块的图片先边缘复制补齐，结果再裁回 `输入尺寸 × 倍率`。推理是确定性的，没有随机种子。

VAE 输出为标准 `VAE` 类型，也可以改接原生 `Load VAE` 加载的 FLUX.1 `ae.safetensors`，二者权重相同。模型的加载、卸载和低显存分块加载由 ComfyUI 管理。

## 示例工作流

`example_workflows/kandinsky_sr_x4.json`：加载图片 → 加载模型 → x4 超分 → 保存。

## 参考

- [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr)（MIT）
- [Kandinsky-ImageSR-2.0 模型卡](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

本项目为独立集成，不附带或重新授权第三方模型权重；transformer 权重为 MIT，VAE 来自 FLUX.1-schnell，为 Apache-2.0。
