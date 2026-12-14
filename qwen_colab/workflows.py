from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_CLIP_NAME = "qwen3vl_8b_int8_convrot.safetensors"
DEFAULT_VAE_NAME = "qwen_image_2.1_vae_bf16.safetensors"
DEFAULT_LORA_NAME = "chatrlabs-omni-turbo-8step-fp32.safetensors"
FP8_UNET_NAME = "qwen-image-2.1-step90000-FP8-comfy.safetensors"
GGUF_Q4_UNET_NAME = "qwen-image-2.1-step90000-Q4_K_M.gguf"
# ComfyUI TextEncodeQwenImage21 defines Autogrow names image_1..image_16
MAX_REFERENCE_IMAGES = 16


@dataclass(frozen=True)
class RuntimeProfile:
    gpu_name: str
    vram_mb: int
    backend: str  # "fp8" or "gguf"
    unet_filename: str
    comfy_flags: list[str]


def select_runtime_profile(gpu_name: str, vram_mb: int) -> RuntimeProfile:
    upper = gpu_name.upper()
    if "T4" in upper or vram_mb < 20000:
        return RuntimeProfile(
            gpu_name=gpu_name,
            vram_mb=vram_mb,
            backend="gguf",
            unet_filename=GGUF_Q4_UNET_NAME,
            comfy_flags=["--force-fp16", "--disable-comfy-compiler"],
        )
    return RuntimeProfile(
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        backend="fp8",
        unet_filename=FP8_UNET_NAME,
        comfy_flags=[],
    )


def _model_chain_nodes(
    *,
    backend: str,
    unet_name: str,
    lora_name: str | None,
    width: int,
    height: int,
) -> tuple[dict[str, Any], list[Any]]:
    nodes: dict[str, Any] = {}
    if backend == "gguf":
        nodes["1"] = {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": unet_name},
        }
    else:
        nodes["1"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        }

    model_ref: list[Any] = ["1", 0]
    if lora_name:
        nodes["11"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": 1.0,
            },
        }
        model_ref = ["11", 0]

    nodes["12"] = {
        "class_type": "QwenImage21Cache",
        "inputs": {"model": model_ref, "device": "auto", "dtype": "default"},
    }
    nodes["13"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": ["12", 0],
            "max_shift": 0.6935483870967742,
            "base_shift": 0.5,
            "width": width,
            "height": height,
        },
    }
    return nodes, ["13", 0]


def build_t2i_workflow(
    *,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    backend: str = "fp8",
    unet_name: str = FP8_UNET_NAME,
    clip_name: str = DEFAULT_CLIP_NAME,
    vae_name: str = DEFAULT_VAE_NAME,
    lora_name: str | None = DEFAULT_LORA_NAME,
    steps: int = 8,
    cfg: float = 1.0,
    negative_prompt: str = "",
    filename_prefix: str = "qwen_t2i",
) -> dict[str, Any]:
    wf, final_model = _model_chain_nodes(
        backend=backend,
        unet_name=unet_name,
        lora_name=lora_name,
        width=width,
        height=height,
    )
    wf["2"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
    }
    wf["3"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": vae_name},
    }
    wf["4"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": {
            "clip": ["2", 0],
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "resolution": max(width, height),
        },
    }
    wf["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    wf["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": final_model,
            "positive": ["4", 0],
            "negative": ["4", 1],
            "latent_image": ["5", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    wf["7"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["6", 0], "vae": ["3", 0]},
    }
    wf["8"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix},
    }
    return wf


def build_anchored_workflow(
    *,
    prompt: str,
    reference_images: list[str],
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    backend: str = "fp8",
    unet_name: str = FP8_UNET_NAME,
    clip_name: str = DEFAULT_CLIP_NAME,
    vae_name: str = DEFAULT_VAE_NAME,
    lora_name: str | None = DEFAULT_LORA_NAME,
    steps: int = 8,
    cfg: float = 1.0,
    negative_prompt: str = "",
    filename_prefix: str = "qwen_anchored",
    max_refs: int = MAX_REFERENCE_IMAGES,
) -> dict[str, Any]:
    if not reference_images:
        return build_t2i_workflow(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            backend=backend,
            unet_name=unet_name,
            clip_name=clip_name,
            vae_name=vae_name,
            lora_name=lora_name,
            steps=steps,
            cfg=cfg,
            negative_prompt=negative_prompt,
            filename_prefix=filename_prefix,
        )

    wf = build_t2i_workflow(
        prompt=prompt,
        width=width,
        height=height,
        seed=seed,
        backend=backend,
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        lora_name=lora_name,
        steps=steps,
        cfg=cfg,
        negative_prompt=negative_prompt,
        filename_prefix=filename_prefix,
    )
    wf["4"]["inputs"]["vae"] = ["3", 0]
    cap = max(1, min(MAX_REFERENCE_IMAGES, int(max_refs)))
    for idx, img_name in enumerate(reference_images[:cap], start=1):
        # Keep IDs "20", "21" for slots 1-2 (compatible with img2img nodes "22"/"23"),
        # and use "30"+ for slots 3..16 to avoid any node ID collision.
        load_id = str(19 + idx) if idx <= 2 else str(27 + idx)
        wf[load_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": img_name},
        }
        wf["4"]["inputs"][f"images.image_{idx}"] = [load_id, 0]
    return wf


def build_img2img_workflow(
    *,
    prompt: str,
    reference_images: list[str],
    width: int = 1024,
    height: int = 1024,
    denoise: float = 1.0,
    i2i_mode: str = "omni",  # "omni" or "denoise"
    seed: int = 42,
    backend: str = "fp8",
    unet_name: str = FP8_UNET_NAME,
    clip_name: str = DEFAULT_CLIP_NAME,
    vae_name: str = DEFAULT_VAE_NAME,
    lora_name: str | None = DEFAULT_LORA_NAME,
    steps: int = 8,
    cfg: float = 1.0,
    negative_prompt: str = "",
    filename_prefix: str = "qwen_i2i",
) -> dict[str, Any]:
    if not reference_images:
        raise ValueError("build_img2img_workflow requires at least one reference image")

    wf = build_anchored_workflow(
        prompt=prompt,
        reference_images=reference_images,
        width=width,
        height=height,
        seed=seed,
        backend=backend,
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        lora_name=lora_name,
        steps=steps,
        cfg=cfg,
        negative_prompt=negative_prompt,
        filename_prefix=filename_prefix,
    )
    if i2i_mode == "denoise":
        wf["22"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["20", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
        }
        wf["23"] = {
            "class_type": "VAEEncode",
            "inputs": {
                "pixels": ["22", 0],
                "vae": ["3", 0],
            },
        }
        wf["6"]["inputs"]["latent_image"] = ["23", 0]
        wf["6"]["inputs"]["denoise"] = float(max(0.05, min(1.0, denoise)))
    return wf

