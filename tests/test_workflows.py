import pytest

from qwen_colab.workflows import (
    build_anchored_workflow,
    build_img2img_workflow,
    build_t2i_workflow,
    select_runtime_profile,
)


def test_select_runtime_profile_prefers_fp8_on_l4():
    profile = select_runtime_profile("NVIDIA L4", 23034)
    assert profile.backend == "fp8"
    assert profile.unet_filename == "qwen-image-2.1-step90000-FP8-comfy.safetensors"
    assert profile.comfy_flags == []

    a100 = select_runtime_profile("NVIDIA A100-SXM4-40GB", 40960)
    assert a100.backend == "fp8"
    assert "--highvram" not in a100.comfy_flags


def test_select_runtime_profile_uses_gguf_and_fp16_pair_on_t4():
    profile = select_runtime_profile("Tesla T4", 15360)
    assert profile.backend == "gguf"
    assert profile.unet_filename == "qwen-image-2.1-step90000-Q4_K_M.gguf"
    assert profile.comfy_flags == ["--force-fp16", "--disable-comfy-compiler"]


def test_build_t2i_workflow_wires_turbo_lora_and_cache_for_fp8():
    wf = build_t2i_workflow(
        prompt="A rainy neon alley in Chongqing at midnight",
        width=1024,
        height=1024,
        seed=42,
        backend="fp8",
        unet_name="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        lora_name="chatrlabs-omni-turbo-8step-fp32.safetensors",
        steps=8,
        cfg=1.0,
        filename_prefix="scene_001",
    )
    assert wf["1"]["class_type"] == "UNETLoader"
    assert wf["1"]["inputs"]["unet_name"] == "qwen-image-2.1-step90000-FP8-comfy.safetensors"
    assert wf["11"]["class_type"] == "LoraLoaderModelOnly"
    assert wf["11"]["inputs"]["lora_name"] == "chatrlabs-omni-turbo-8step-fp32.safetensors"
    assert wf["12"]["class_type"] == "QwenImage21Cache"
    assert wf["13"]["class_type"] == "ModelSamplingFlux"
    assert wf["4"]["class_type"] == "TextEncodeQwenImage21"
    assert "vae" not in wf["4"]["inputs"]
    assert wf["6"]["inputs"]["steps"] == 8
    assert wf["6"]["inputs"]["cfg"] == 1.0


def test_build_anchored_workflow_wires_vae_and_two_reference_images():
    wf = build_anchored_workflow(
        prompt="Keep <image1> and <image2> identity, standing on a snowy bridge",
        reference_images=["anchor_lin.png", "anchor_shen.png"],
        width=896,
        height=1152,
        seed=99,
        backend="fp8",
        unet_name="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        lora_name="chatrlabs-omni-turbo-8step-fp32.safetensors",
        steps=8,
        cfg=1.0,
        filename_prefix="scene_002",
    )
    encode_inputs = wf["4"]["inputs"]
    assert encode_inputs["vae"] == ["3", 0]
    assert encode_inputs["images.image_1"] == ["20", 0]
    assert encode_inputs["images.image_2"] == ["21", 0]
    assert wf["20"]["class_type"] == "LoadImage"
    assert wf["20"]["inputs"]["image"] == "anchor_lin.png"
    assert wf["21"]["inputs"]["image"] == "anchor_shen.png"
    assert wf["5"]["inputs"]["width"] == 896
    assert wf["5"]["inputs"]["height"] == 1152


def test_build_img2img_workflow_supports_denoise_vae_encode_and_omni_edit():
    # Classic latent denoise < 1.0 mode
    wf = build_img2img_workflow(
        prompt="Turn into watercolor illustration, keep composition",
        reference_images=["source.png"],
        width=1024,
        height=1024,
        denoise=0.65,
        i2i_mode="denoise",
        seed=7,
        backend="fp8",
    )
    assert wf["22"]["class_type"] == "ImageScale"
    assert wf["23"]["class_type"] == "VAEEncode"
    assert wf["6"]["inputs"]["latent_image"] == ["23", 0]
    assert wf["6"]["inputs"]["denoise"] == 0.65

    # Omni reference edit mode (denoise=1.0 on EmptyLatentImage with <image1>/<image2> conditioning)
    wf_omni = build_img2img_workflow(
        prompt="Keep <image1> face, wear outfit from <image2> on a rainy street",
        reference_images=["face.png", "outfit.png"],
        width=896,
        height=1152,
        denoise=1.0,
        i2i_mode="omni",
        seed=8,
        backend="fp8",
    )
    assert wf_omni["6"]["inputs"]["latent_image"] == ["5", 0]
    assert wf_omni["4"]["inputs"]["images.image_1"] == ["20", 0]
    assert wf_omni["4"]["inputs"]["images.image_2"] == ["21", 0]


def test_build_anchored_and_img2img_workflow_support_many_reference_images_without_node_collision():
    refs = [f"ref_{i}.png" for i in range(1, 6)]
    wf = build_anchored_workflow(
        prompt="Combine <image1>..<image5>",
        reference_images=refs,
        width=1024,
        height=1024,
    )
    enc = wf["4"]["inputs"]
    assert enc["resolution"] == 512
    assert enc["images.image_1"] == ["20", 0]
    assert enc["images.image_2"] == ["21", 0]
    assert enc["images.image_3"] == ["30", 0]
    assert enc["images.image_4"] == ["31", 0]
    assert enc["images.image_5"] == ["32", 0]
    assert wf["32"]["inputs"]["image"] == "ref_5.png"

    wf_denoise = build_img2img_workflow(
        prompt="Denoise with 5 refs",
        reference_images=refs,
        denoise=0.6,
        i2i_mode="denoise",
    )
    assert wf_denoise["22"]["class_type"] == "ImageScale"
    assert wf_denoise["23"]["class_type"] == "VAEEncode"
    assert wf_denoise["4"]["inputs"]["images.image_5"] == ["32", 0]


def test_snap_h3_frame_count_and_video_profile_selection():
    from qwen_colab.workflows import (
        H3_VIDEO_CLIP_NVFP4,
        H3_VIDEO_UNET_INT8,
        H3_VIDEO_UNET_W6A8,
        select_h3_video_profile,
        snap_h3_frame_count,
    )

    assert snap_h3_frame_count(5.0) == 124
    assert snap_h3_frame_count(3.0) == 73
    assert snap_h3_frame_count(8.0) == 192
    assert (snap_h3_frame_count(4.2) - 5) % 17 == 0

    l4 = select_h3_video_profile("NVIDIA L4", 23034)
    assert l4.unet_filename == H3_VIDEO_UNET_W6A8
    assert l4.clip_filename == H3_VIDEO_CLIP_NVFP4
    assert l4.two_phase is True

    a100 = select_h3_video_profile("NVIDIA A100-SXM4-40GB", 40960)
    assert a100.unet_filename == H3_VIDEO_UNET_INT8
    assert a100.two_phase is True

    h100 = select_h3_video_profile("NVIDIA H100 80GB HBM3", 81559)
    assert h100.unet_filename == H3_VIDEO_UNET_INT8
    assert h100.two_phase is False


def test_build_h3_video_two_phase_and_singlepass_workflows():
    from qwen_colab.workflows import (
        H3_VIDEO_LORA_4STEP,
        H3_VIDEO_LORA_8STEP,
        H3_VIDEO_VAE_AUDIO,
        H3_VIDEO_VAE_ENCODE,
        H3_VIDEO_VAE_SOL,
        build_h3_video_encode_workflow,
        build_h3_video_render_workflow,
        build_h3_video_singlepass_workflow,
    )

    # Phase 1: FL2VA (first + last frame)
    wf_enc = build_h3_video_encode_workflow(
        prompt="Courtyard wind rustling bamboo",
        width=640,
        height=832,
        length=124,
        first_frame="start.png",
        last_frame="end.png",
        cache_path="/tmp/h3_cache.pt",
    )
    assert wf_enc["1"]["class_type"] == "CLIPLoader"
    assert wf_enc["1"]["inputs"]["type"] == "minimax"
    assert wf_enc["2"]["inputs"]["vae_name"] == H3_VIDEO_VAE_ENCODE
    assert wf_enc["4"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert wf_enc["4"]["inputs"]["first_frame"] == ["30", 0]
    assert wf_enc["4"]["inputs"]["last_frame"] == ["31", 0]
    assert wf_enc["5"]["class_type"] == "SaveH3AVCondLatent"
    assert wf_enc["5"]["inputs"]["cache_path"] == "/tmp/h3_cache.pt"

    # Phase 1: pure T2VA (no keyframes)
    wf_t2v_enc = build_h3_video_encode_workflow(
        prompt="Moonlit river boat drifting slowly",
        width=832,
        height=640,
        length=73,
        cache_path="/tmp/t2v.pt",
    )
    assert "first_frame" not in wf_t2v_enc["4"]["inputs"]
    assert "last_frame" not in wf_t2v_enc["4"]["inputs"]

    # Phase 2: 8-step turbo + optional extra LoRA + SOL-VAE decode + Audio VAE + SaveVideo
    wf_ren = build_h3_video_render_workflow(
        cache_path="/tmp/h3_cache.pt",
        seed=77,
        steps=8,
        lora_name=H3_VIDEO_LORA_8STEP,
        extra_lora_name="custom_motion.safetensors",
        extra_lora_strength=0.75,
        filename_prefix="video/test_clip",
    )
    assert wf_ren["1"]["class_type"] == "UNETLoader"
    assert wf_ren["2"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_ren["2"]["inputs"]["lora_name"] == H3_VIDEO_LORA_8STEP
    assert wf_ren["20"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_ren["20"]["inputs"]["lora_name"] == "custom_motion.safetensors"
    assert wf_ren["20"]["inputs"]["strength_model"] == 0.75
    assert wf_ren["3"]["class_type"] == "MiniMaxH3SigmaShift"
    assert wf_ren["3"]["inputs"]["shift_video"] == 6.0
    assert wf_ren["10"]["inputs"]["vae_name"] == H3_VIDEO_VAE_SOL
    assert wf_ren["11"]["inputs"]["vae_name"] == H3_VIDEO_VAE_AUDIO
    assert wf_ren["14"]["class_type"] == "CreateVideo"
    assert wf_ren["15"]["class_type"] == "SaveVideo"
    assert wf_ren["15"]["inputs"]["format"] == "mp4"

    # Single-pass workflow for 80GB+ GPUs
    wf_sp = build_h3_video_singlepass_workflow(
        prompt="Gentle breeze in courtyard",
        width=640,
        height=832,
        length=124,
        first_frame="start.png",
        seed=42,
        steps=4,
        lora_name=H3_VIDEO_LORA_4STEP,
        filename_prefix="video/sp_clip",
    )
    assert wf_sp["4"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert wf_sp["10"]["inputs"]["vae_name"] == H3_VIDEO_VAE_SOL
    assert wf_sp["15"]["class_type"] == "SaveVideo"


def test_h3_ref2va_and_motion_context_workflows():
    from qwen_colab.workflows import (
        H3_REF2VA_LORA_4STEP,
        H3_REF2VA_UNET_INT8,
        H3_REF2VA_UNET_W6A8,
        build_h3_ref2va_encode_workflow,
        build_h3_video_render_workflow,
        plan_video_continuity_chains,
        select_h3_video_profile,
    )

    l4_ref = select_h3_video_profile("NVIDIA L4", 23034, variant="ref2va")
    assert l4_ref.variant == "ref2va"
    assert l4_ref.unet_filename == H3_REF2VA_UNET_W6A8
    assert l4_ref.two_phase is True

    h100_ref = select_h3_video_profile("NVIDIA H100", 81559, variant="ref2va")
    assert h100_ref.unet_filename == H3_REF2VA_UNET_INT8
    assert h100_ref.two_phase is False

    wf_ref_enc = build_h3_ref2va_encode_workflow(
        prompt="<Picture 1> speaks softly to <Picture 2> under lantern light",
        reference_images=["char_a.png", "char_b.png"],
        width=640,
        height=832,
        length=124,
        cache_path="/tmp/ref_cond.pt",
    )
    assert wf_ref_enc["4"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert wf_ref_enc["4"]["inputs"]["ref_image_size"] == "match"
    assert wf_ref_enc["4"]["inputs"]["ref_images.ref_image_0"] == ["30", 0]
    assert wf_ref_enc["4"]["inputs"]["ref_images.ref_image_1"] == ["31", 0]
    assert wf_ref_enc["30"]["inputs"]["image"] == "char_a.png"
    assert wf_ref_enc["31"]["inputs"]["image"] == "char_b.png"
    assert wf_ref_enc["5"]["class_type"] == "SaveH3AVCondLatent"

    # Phase 2 with NikoDemon80 H3 Motion Context latent chaining + Trim + SaveLatent
    wf_mc = build_h3_video_render_workflow(
        cache_path="/tmp/ref_cond.pt",
        seed=42,
        steps=4,
        unet_name=H3_REF2VA_UNET_W6A8,
        lora_name=H3_REF2VA_LORA_4STEP,
        motion_context_dir="h3_context/chain_01",
        prev_clip_index=1,
        save_clip_index=2,
        context_length="22",
        audio_context_length=18,
        geiru_drop=True,
        is_last_clip=False,
        filename_prefix="video/mc_clip_2",
    )
    assert wf_mc["21"]["class_type"] == "MiniMaxH3MotionContextLoadLatent"
    assert wf_mc["21"]["inputs"]["latent_path"] == "h3_context/chain_01"
    assert wf_mc["21"]["inputs"]["clip_index"] == 1
    assert wf_mc["22"]["class_type"] == "MiniMaxH3MotionContext"
    assert wf_mc["22"]["inputs"]["context_latent"] == ["21", 0]
    assert wf_mc["22"]["inputs"]["hold"] == "masked"
    assert wf_mc["22"]["inputs"]["geiru_drop"] is True
    assert wf_mc["5"]["inputs"]["conditioning"] == ["22", 0]
    assert wf_mc["9"]["inputs"]["latent_image"] == ["22", 2]
    assert wf_mc["23"]["class_type"] == "MiniMaxH3MotionContextSaveLatent"
    assert wf_mc["23"]["inputs"]["clip_index"] == 2
    assert wf_mc["24"]["class_type"] == "MiniMaxH3MotionContextTrim"
    assert wf_mc["24"]["inputs"]["trim_frames"] == ["22", 1]
    assert wf_mc["24"]["inputs"]["geiru_drop"] == ["22", 3]
    assert wf_mc["24"]["inputs"]["last_clip"] is False
    assert wf_mc["14"]["inputs"]["images"] == ["24", 0]
    assert wf_mc["14"]["inputs"]["audio"] == ["24", 1]

    # Continuity planner: chain overlapping characters up to chain_max_len, break on cast jump or chapter change
    scenes = [
        {"scene_id": "s1", "chapter_index": 1, "character_ids": ["a", "b"]},
        {"scene_id": "s2", "chapter_index": 1, "character_ids": ["a"]},
        {"scene_id": "s3", "chapter_index": 1, "character_ids": ["a"]},  # hits chain_max_len=2 -> fresh chain!
        {"scene_id": "s4", "chapter_index": 1, "character_ids": ["c"]},  # cast jump -> fresh chain!
        {"scene_id": "s5", "chapter_index": 2, "character_ids": ["c"]},  # chapter jump -> fresh chain!
    ]
    plan = plan_video_continuity_chains(scenes, continuity_mode="motion_chain", chain_max_len=2)
    assert [(p["prev_clip_index"], p["save_clip_index"], p["is_last_clip"]) for p in plan] == [
        (0, 1, False),
        (1, 2, True),
        (0, 1, True),
        (0, 1, True),
        (0, 1, True),
    ]
    assert plan[0]["chain_id"] == plan[1]["chain_id"]
    assert plan[2]["chain_id"] != plan[1]["chain_id"]



