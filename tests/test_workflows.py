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

