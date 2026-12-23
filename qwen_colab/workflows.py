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

# MiniMax-H3 Audio-Video (FL2VA: T2VA + I2V + First/Last-Frame) verified Comfy-Org filenames
H3_VIDEO_UNET_W6A8 = "minimax_h3_fl2va_pruned_w6a8.safetensors"
H3_VIDEO_UNET_INT8 = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_VIDEO_UNET_FULL_INT8 = "minimax_h3_fl2va_int8_convrot.safetensors"
H3_VIDEO_CLIP_NVFP4 = "qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors"
H3_VIDEO_VAE_ENCODE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_VIDEO_VAE_ENCODE_FP16 = "minimax_h3_video_vae_fp16.safetensors"
H3_VIDEO_VAE_SOL = "minimax_h3_sol_vae_int8_convrot.safetensors"
H3_VIDEO_VAE_SOL_FP16 = "minimax_h3_sol_vae_fp16.safetensors"
H3_VIDEO_VAE_AUDIO = "minimax_h3_audio_vae_fp32.safetensors"
H3_VIDEO_LORA_4STEP = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
H3_VIDEO_LORA_8STEP = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

# MiniMax-H3 Ref2VA (Multi-Reference Audio-Video: up to 9 images directly -> AV movie)
H3_REF2VA_UNET_W6A8 = "minimax_h3_ref2va_pruned_w6a8.safetensors"
H3_REF2VA_UNET_INT8 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_REF2VA_LORA_4STEP = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
MAX_H3_REF_IMAGES = 9


@dataclass(frozen=True)
class H3VideoProfile:
    gpu_name: str
    vram_mb: int
    unet_filename: str
    clip_filename: str
    vae_encode_filename: str
    vae_decode_filename: str
    vae_audio_filename: str
    two_phase: bool
    variant: str = "fl2va"


def snap_h3_frame_count(duration_sec: float, fps: int = 24) -> int:
    """Snap target duration (seconds) up to MiniMax-H3's native 17k+5 frame grid."""
    raw = max(5, int(round(max(0.5, float(duration_sec)) * max(1, int(fps)))))
    rem = (raw - 5) % 17
    return raw if rem == 0 else raw + (17 - rem)


def select_h3_video_profile(
    gpu_name: str,
    vram_mb: int,
    *,
    variant: str = "fl2va",
    cinema_full: bool = False,
) -> H3VideoProfile:
    """Choose optimal MiniMax-H3 video quantization + two-phase VRAM staging by GPU VRAM.

    - < 36 GB (L4 24GB): W6A8 DiT (14.89 GiB) + Heretic NVFP4 TE (14.61 GiB) + Two-Phase cache
    - 36-69 GB (A100 40GB): INT8-ConvRot DiT (19.53 GiB) + Heretic NVFP4 TE + Two-Phase cache
    - >= 70 GB (A100/H100 80GB / G4 96GB): single-pass resident; when `cinema_full=True` on FL2VA,
      uses FULL UNPRUNED 31.7 GiB FL2VA + FP16 Video VAE + FP16 SOL-VAE for peak cinema sharpness!
    """
    var = "ref2va" if (variant or "").strip().lower() == "ref2va" else "fl2va"
    use_w6a8 = vram_mb < 36000
    two_phase = vram_mb < 70000
    use_full_cinema = bool(cinema_full and not two_phase and var == "fl2va")
    if var == "ref2va":
        unet_name = H3_REF2VA_UNET_W6A8 if use_w6a8 else H3_REF2VA_UNET_INT8
    elif use_full_cinema:
        unet_name = H3_VIDEO_UNET_FULL_INT8
    else:
        unet_name = H3_VIDEO_UNET_W6A8 if use_w6a8 else H3_VIDEO_UNET_INT8
    return H3VideoProfile(
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        unet_filename=unet_name,
        clip_filename=H3_VIDEO_CLIP_NVFP4,
        vae_encode_filename=H3_VIDEO_VAE_ENCODE_FP16 if use_full_cinema else H3_VIDEO_VAE_ENCODE,
        vae_decode_filename=H3_VIDEO_VAE_SOL_FP16 if use_full_cinema else H3_VIDEO_VAE_SOL,
        vae_audio_filename=H3_VIDEO_VAE_AUDIO,
        two_phase=two_phase,
        variant=var,
    )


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
    # Keep ComfyUI in NORMAL_VRAM (no --highvram) on 24GB-96GB GPUs so comfy-aimdo keeps active
    # weights 100% in GPU VRAM while cleanly evicting between Qwen-Image-2.1 (26GB) and MiniMax-H3 (55GB)
    return RuntimeProfile(
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        backend="fp8",
        unet_filename=FP8_UNET_NAME,
        comfy_flags=[],
    )


def choose_reference_resolution(ref_count: int, width: int, height: int) -> int:
    """Choose optimal reference-image encoding resolution for TextEncodeQwenImage21.

    Output resolution is still controlled by EmptyLatentImage (width x height); scaling
    reference images down from 1152 to 512-768 cuts quadratic DiT self-attention cost by
    3x-10x while preserving full facial identity fidelity.
    """
    if ref_count <= 0:
        return max(width, height)
    if ref_count == 1:
        return min(768, max(width, height))
    if ref_count == 2:
        return min(640, max(width, height))
    return min(512, max(width, height))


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
    ref_resolution: int | None = None,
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
    cap = max(1, min(MAX_REFERENCE_IMAGES, int(max_refs)))
    chosen_refs = reference_images[:cap]
    wf["4"]["inputs"]["vae"] = ["3", 0]
    wf["4"]["inputs"]["resolution"] = (
        int(ref_resolution)
        if (ref_resolution is not None and int(ref_resolution) > 0)
        else choose_reference_resolution(len(chosen_refs), width, height)
    )
    for idx, img_name in enumerate(chosen_refs, start=1):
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
    ref_resolution: int | None = None,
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
        ref_resolution=ref_resolution,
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


def _wire_h3_model_chain(
    *,
    unet_name: str,
    lora_name: str | None,
    extra_lora_name: str | None,
    extra_lora_strength: float,
    shift_video: float | None,
) -> tuple[dict[str, Any], list[Any]]:
    wf: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
    }
    model_ref: list[Any] = ["1", 0]
    if lora_name:
        wf["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": lora_name, "strength_model": 1.0},
        }
        model_ref = ["2", 0]
    if extra_lora_name:
        wf["20"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": extra_lora_name,
                "strength_model": float(max(0.0, min(2.0, extra_lora_strength))),
            },
        }
        model_ref = ["20", 0]
    if shift_video is not None and shift_video > 0:
        wf["3"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": model_ref,
                "shift_video": float(shift_video),
                "shift_audio": 3.0,
            },
        }
        model_ref = ["3", 0]
    return wf, model_ref


def build_h3_video_encode_workflow(
    *,
    prompt: str,
    width: int = 640,
    height: int = 832,
    length: int = 124,
    first_frame: str | None = None,
    last_frame: str | None = None,
    clip_name: str = H3_VIDEO_CLIP_NVFP4,
    vae_encode_name: str = H3_VIDEO_VAE_ENCODE,
    cache_path: str = "/content/h3_cond_cache/item.pt",
) -> dict[str, Any]:
    """Phase 1 of Two-Phase H3 Video: load ONLY 32B TE + encode VAE and save AV conditioning to disk."""
    w = max(64, (int(width) // 32) * 32)
    h = max(64, (int(height) // 32) * 32)
    wf: dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_encode_name},
        },
    }
    cond_inputs: dict[str, Any] = {
        "clip": ["1", 0],
        "vae": ["2", 0],
        "prompt": prompt,
        "width": w,
        "height": h,
        "length": int(length),
    }
    if first_frame:
        wf["30"] = {"class_type": "LoadImage", "inputs": {"image": first_frame}}
        cond_inputs["first_frame"] = ["30", 0]
    if last_frame:
        wf["31"] = {"class_type": "LoadImage", "inputs": {"image": last_frame}}
        cond_inputs["last_frame"] = ["31", 0]
    wf["4"] = {
        "class_type": "MiniMaxH3ImageToVideo",
        "inputs": cond_inputs,
    }
    wf["5"] = {
        "class_type": "SaveH3AVCondLatent",
        "inputs": {
            "positive": ["4", 0],
            "latent": ["4", 1],
            "cache_path": cache_path,
        },
    }
    return wf


def build_h3_ref2va_encode_workflow(
    *,
    prompt: str,
    reference_images: list[str] | None = None,
    width: int = 640,
    height: int = 832,
    length: int = 124,
    ref_image_size: str = "match",
    clip_name: str = H3_VIDEO_CLIP_NVFP4,
    vae_encode_name: str = H3_VIDEO_VAE_ENCODE,
    cache_path: str = "/content/h3_cond_cache/ref_item.pt",
) -> dict[str, Any]:
    """Phase 1 of Two-Phase H3 Ref2VA: encode prompt + up to 9 character/scene reference images."""
    w = max(64, (int(width) // 32) * 32)
    h = max(64, (int(height) // 32) * 32)
    wf: dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_encode_name},
        },
    }
    cond_inputs: dict[str, Any] = {
        "clip": ["1", 0],
        "vae": ["2", 0],
        "prompt": prompt,
        "width": w,
        "height": h,
        "length": int(length),
        "ref_image_size": ref_image_size if ref_image_size in ("match", "max") else "match",
    }
    refs = [r for r in (reference_images or []) if r][:MAX_H3_REF_IMAGES]
    for idx, fname in enumerate(refs):
        nid = str(30 + idx)
        wf[nid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
        # ComfyUI V3 Autogrow dotted key verified in upstream MiniMaxH3ReferenceToVideo
        cond_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]
    wf["4"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": cond_inputs,
    }
    wf["5"] = {
        "class_type": "SaveH3AVCondLatent",
        "inputs": {
            "positive": ["4", 0],
            "latent": ["4", 1],
            "cache_path": cache_path,
        },
    }
    return wf


def plan_video_continuity_chains(
    scenes: list[dict[str, Any]],
    *,
    continuity_mode: str = "independent",
    chain_max_len: int = 5,
) -> list[dict[str, Any]]:
    """Assign Motion-Context chain slots to ordered scenes (mixing long takes and clean cuts).

    - `independent`: every scene renders independently (prev_clip_index=0, save_clip_index=0)
    - `motion_chain`: chain consecutive scenes within the same chapter when characters overlap
      up to `chain_max_len` clips (~20-25s continuous take), starting a fresh chain on cast/chapter cuts
    - `force_chain`: chain consecutive scenes in the same chapter up to `chain_max_len` regardless of cast
    """
    mode = (continuity_mode or "independent").strip().lower()
    max_len = max(1, int(chain_max_len) or 5)
    plan: list[dict[str, Any]] = []
    if mode not in ("motion_chain", "force_chain"):
        for idx, sc in enumerate(scenes):
            plan.append(
                {
                    "scene_id": str(sc.get("scene_id") or f"sc_{idx:04d}"),
                    "chain_id": "",
                    "prev_clip_index": 0,
                    "save_clip_index": 0,
                    "is_last_clip": True,
                }
            )
        return plan

    chain_num = 0
    cur_len = 0
    prev_ch: int | None = None
    prev_chars: set[str] = set()

    for idx, sc in enumerate(scenes):
        sid = str(sc.get("scene_id") or f"sc_{idx:04d}")
        ch = int(sc.get("chapter_index") or 0)
        cur_chars = {str(c).strip() for c in (sc.get("character_ids") or []) if str(c).strip()}

        can_continue = False
        if idx > 0 and prev_ch == ch and cur_len < max_len:
            if mode == "force_chain":
                can_continue = True
            else:
                # Continue when cast overlaps or neither scene specifies explicit character_ids
                can_continue = (not prev_chars and not cur_chars) or bool(prev_chars & cur_chars)

        if can_continue:
            prev_idx = cur_len
            cur_len += 1
        else:
            if plan:
                plan[-1]["is_last_clip"] = True
            chain_num += 1
            prev_idx = 0
            cur_len = 1

        plan.append(
            {
                "scene_id": sid,
                "chain_id": f"c{chain_num:04d}",
                "prev_clip_index": prev_idx,
                "save_clip_index": cur_len,
                "is_last_clip": False,
            }
        )
        prev_ch = ch
        prev_chars = cur_chars

    if plan:
        plan[-1]["is_last_clip"] = True
    return plan


def build_h3_video_render_workflow(
    *,
    cache_path: str,
    seed: int = 42,
    steps: int = 8,
    unet_name: str = H3_VIDEO_UNET_W6A8,
    lora_name: str | None = H3_VIDEO_LORA_8STEP,
    extra_lora_name: str | None = None,
    extra_lora_strength: float = 0.8,
    shift_video: float | None = 6.0,
    vae_decode_name: str = H3_VIDEO_VAE_SOL,
    vae_audio_name: str = H3_VIDEO_VAE_AUDIO,
    fps: float = 24.0,
    filename_prefix: str = "video/h3_clip",
    motion_context_dir: str = "",
    prev_clip_index: int = 0,
    save_clip_index: int = 0,
    context_length: str = "22",
    audio_context_length: int = 18,
    geiru_drop: bool = True,
    is_last_clip: bool = True,
) -> dict[str, Any]:
    """Phase 2 of Two-Phase H3 Video: load ONLY DiT + SOL-VAE + Audio VAE and sample from cached conditioning.

    When `motion_context_dir` is provided (with NikoDemon80/ComfyUI-H3-Motion-Context installed),
    injects latent-to-latent video+audio continuation (`MiniMaxH3MotionContext`), saves the clip's
    AV latent for the next segment, and trims overlapping heads + 8.3ms audio grid drift via
    `MiniMaxH3MotionContextTrim`.
    """
    wf, model_ref = _wire_h3_model_chain(
        unet_name=unet_name,
        lora_name=lora_name,
        extra_lora_name=extra_lora_name,
        extra_lora_strength=extra_lora_strength,
        shift_video=shift_video,
    )
    wf["4"] = {
        "class_type": "LoadH3AVCondLatent",
        "inputs": {"cache_path": cache_path},
    }
    wf["10"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_decode_name}}
    wf["11"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_audio_name}}

    use_mc = bool((motion_context_dir or "").strip()) and (int(prev_clip_index) > 0 or int(save_clip_index) > 0)
    if use_mc:
        mc_dir = motion_context_dir.strip().strip("/")
        ctx_len = str(context_length) if str(context_length) in ("5", "22", "39", "56") else "22"
        wf["21"] = {
            "class_type": "MiniMaxH3MotionContextLoadLatent",
            "inputs": {
                "latent_path": mc_dir,
                "clip_index": max(0, int(prev_clip_index)),
                "stock_format": False,
                "folder": "output",
            },
        }
        wf["22"] = {
            "class_type": "MiniMaxH3MotionContext",
            "inputs": {
                "conditioning": ["4", 0],
                "vae": ["10", 0],
                "latent": ["4", 1],
                "context_length": ctx_len,
                "audio_context_length": max(0, int(audio_context_length)),
                "hold": "masked",
                "geiru_drop": bool(geiru_drop),
                "sound_release": 20,
                "context_latent": ["21", 0],
            },
        }
        cond_ref: list[Any] = ["22", 0]
        latent_ref: list[Any] = ["22", 2]
    else:
        cond_ref = ["4", 0]
        latent_ref = ["4", 1]

    wf["5"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref, "conditioning": cond_ref},
    }
    wf["6"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": int(seed)},
    }
    wf["7"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "res_multistep"},
    }
    wf["8"] = {
        "class_type": "BasicScheduler",
        "inputs": {"model": model_ref, "scheduler": "simple", "steps": int(steps), "denoise": 1.0},
    }
    wf["9"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["6", 0],
            "guider": ["5", 0],
            "sampler": ["7", 0],
            "sigmas": ["8", 0],
            "latent_image": latent_ref,
        },
    }
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["10", 0]}}
    wf["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["9", 0], "vae": ["11", 0]}}

    if use_mc:
        if int(save_clip_index) > 0:
            wf["23"] = {
                "class_type": "MiniMaxH3MotionContextSaveLatent",
                "inputs": {
                    "latent": ["9", 0],
                    "filename_prefix": f"{mc_dir}/clip",
                    "clip_index": int(save_clip_index),
                    "pin_frames": ["22", 1],
                    "geiru_drop": ["22", 3],
                },
            }
        wf["24"] = {
            "class_type": "MiniMaxH3MotionContextTrim",
            "inputs": {
                "images": ["12", 0],
                "audio": ["13", 0],
                "trim_frames": ["22", 1],
                "fps": float(fps),
                "level_first_frame": False,
                "match_tail": True,
                "geiru_drop": ["22", 3],
                "last_clip": bool(is_last_clip),
            },
        }
        img_out_ref: list[Any] = ["24", 0]
        aud_out_ref: list[Any] = ["24", 1]
    else:
        img_out_ref = ["12", 0]
        aud_out_ref = ["13", 0]

    wf["14"] = {"class_type": "CreateVideo", "inputs": {"images": img_out_ref, "fps": float(fps), "audio": aud_out_ref}}
    wf["15"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["14", 0],
            "filename_prefix": filename_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    }
    return wf


def build_h3_video_singlepass_workflow(
    *,
    prompt: str,
    width: int = 640,
    height: int = 832,
    length: int = 124,
    first_frame: str | None = None,
    last_frame: str | None = None,
    reference_images: list[str] | None = None,
    video_engine: str = "fl2va",
    seed: int = 42,
    steps: int = 8,
    unet_name: str = H3_VIDEO_UNET_INT8,
    clip_name: str = H3_VIDEO_CLIP_NVFP4,
    lora_name: str | None = H3_VIDEO_LORA_8STEP,
    extra_lora_name: str | None = None,
    extra_lora_strength: float = 0.8,
    shift_video: float | None = 6.0,
    vae_encode_name: str = H3_VIDEO_VAE_ENCODE,
    vae_decode_name: str = H3_VIDEO_VAE_SOL,
    vae_audio_name: str = H3_VIDEO_VAE_AUDIO,
    fps: float = 24.0,
    filename_prefix: str = "video/h3_clip",
    motion_context_dir: str = "",
    prev_clip_index: int = 0,
    save_clip_index: int = 0,
    context_length: str = "22",
    audio_context_length: int = 18,
    geiru_drop: bool = True,
    is_last_clip: bool = True,
) -> dict[str, Any]:
    """Single-pass H3 Audio-Video workflow for 80GB+ GPUs (H100 / G4 Blackwell)."""
    w = max(64, (int(width) // 32) * 32)
    h = max(64, (int(height) // 32) * 32)
    wf, model_ref = _wire_h3_model_chain(
        unet_name=unet_name,
        lora_name=lora_name,
        extra_lora_name=extra_lora_name,
        extra_lora_strength=extra_lora_strength,
        shift_video=shift_video,
    )
    wf["21"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
    }
    wf["22"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_encode_name}}
    cond_inputs: dict[str, Any] = {
        "clip": ["21", 0],
        "vae": ["22", 0],
        "prompt": prompt,
        "width": w,
        "height": h,
        "length": int(length),
    }
    if (video_engine or "").strip().lower() == "ref2va":
        cond_inputs["ref_image_size"] = "match"
        for idx, fname in enumerate([r for r in (reference_images or []) if r][:MAX_H3_REF_IMAGES]):
            nid = str(30 + idx)
            wf[nid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
            cond_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]
        wf["4"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}
    else:
        if first_frame:
            wf["30"] = {"class_type": "LoadImage", "inputs": {"image": first_frame}}
            cond_inputs["first_frame"] = ["30", 0]
        if last_frame:
            wf["31"] = {"class_type": "LoadImage", "inputs": {"image": last_frame}}
            cond_inputs["last_frame"] = ["31", 0]
        wf["4"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond_inputs}

    wf["10"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_decode_name}}
    wf["11"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_audio_name}}

    use_mc = bool((motion_context_dir or "").strip()) and (int(prev_clip_index) > 0 or int(save_clip_index) > 0)
    if use_mc:
        mc_dir = motion_context_dir.strip().strip("/")
        ctx_len = str(context_length) if str(context_length) in ("5", "22", "39", "56") else "22"
        wf["41"] = {
            "class_type": "MiniMaxH3MotionContextLoadLatent",
            "inputs": {
                "latent_path": mc_dir,
                "clip_index": max(0, int(prev_clip_index)),
                "stock_format": False,
                "folder": "output",
            },
        }
        wf["42"] = {
            "class_type": "MiniMaxH3MotionContext",
            "inputs": {
                "conditioning": ["4", 0],
                "vae": ["10", 0],
                "latent": ["4", 1],
                "context_length": ctx_len,
                "audio_context_length": max(0, int(audio_context_length)),
                "hold": "masked",
                "geiru_drop": bool(geiru_drop),
                "sound_release": 20,
                "context_latent": ["41", 0],
            },
        }
        cond_ref: list[Any] = ["42", 0]
        latent_ref: list[Any] = ["42", 2]
    else:
        cond_ref = ["4", 0]
        latent_ref = ["4", 1]

    wf["5"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": cond_ref}}
    wf["6"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    wf["7"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    wf["8"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    wf["9"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["6", 0],
            "guider": ["5", 0],
            "sampler": ["7", 0],
            "sigmas": ["8", 0],
            "latent_image": latent_ref,
        },
    }
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["10", 0]}}
    wf["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["9", 0], "vae": ["11", 0]}}
    if use_mc:
        if int(save_clip_index) > 0:
            wf["43"] = {
                "class_type": "MiniMaxH3MotionContextSaveLatent",
                "inputs": {
                    "latent": ["9", 0],
                    "filename_prefix": f"{mc_dir}/clip",
                    "clip_index": int(save_clip_index),
                    "pin_frames": ["42", 1],
                    "geiru_drop": ["42", 3],
                },
            }
        wf["44"] = {
            "class_type": "MiniMaxH3MotionContextTrim",
            "inputs": {
                "images": ["12", 0],
                "audio": ["13", 0],
                "trim_frames": ["42", 1],
                "fps": float(fps),
                "level_first_frame": False,
                "match_tail": True,
                "geiru_drop": ["42", 3],
                "last_clip": bool(is_last_clip),
            },
        }
        img_out_ref: list[Any] = ["44", 0]
        aud_out_ref: list[Any] = ["44", 1]
    else:
        img_out_ref = ["12", 0]
        aud_out_ref = ["13", 0]
    wf["14"] = {"class_type": "CreateVideo", "inputs": {"images": img_out_ref, "fps": float(fps), "audio": aud_out_ref}}
    wf["15"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["14", 0],
            "filename_prefix": filename_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    }
    return wf

