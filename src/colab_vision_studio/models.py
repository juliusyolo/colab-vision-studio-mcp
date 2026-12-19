"""Registry of mainstream open-source Cutout/Segmentation/Depth, Super-Resolution/Frame Interpolation, and Talking-Head Lip-Sync models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class VisionModelSpec:
    key: str
    task: str  # "segment" | "enhance" | "lipsync" | "all"
    display_name: str
    family: str
    backend: str
    repo_id: str
    license: str
    gated: bool
    recommended_gpu: str
    min_gpu: str
    capabilities: Tuple[str, ...]
    supported_inputs: Tuple[str, ...]
    default_output_format: str
    notes: str = ""
    extra_defaults: Dict[str, Any] = field(default_factory=dict)


DEFAULT_SEGMENT_MODEL = "birefnet"
DEFAULT_ENHANCE_MODEL = "realesrgan-x4"
DEFAULT_LIPSYNC_MODEL = "latentsync-1.5"

VISION_MODELS: Dict[str, VisionModelSpec] = {
    # =========================================================================
    # Modality 1: Cutout, Segmentation & Depth (`vision_segment`)
    # =========================================================================
    "birefnet": VisionModelSpec(
        key="birefnet",
        task="segment",
        display_name="BiRefNet (SOTA Hair-Level Transparent RGBA Cutout)",
        family="birefnet",
        backend="birefnet",
        repo_id="ZhengPeng7/BiRefNet",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("cutout", "alpha_matting", "binary_mask", "bg_replace", "image", "video"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Default ungated MIT SOTA dichotomous image segmentation for crisp hair/product RGBA cutouts and masks.",
        extra_defaults={"max_resolution": 1024},
    ),
    "birefnet-portrait": VisionModelSpec(
        key="birefnet-portrait",
        task="segment",
        display_name="BiRefNet Portrait (Portrait-Tuned Cutout & Matting)",
        family="birefnet",
        backend="birefnet",
        repo_id="ZhengPeng7/BiRefNet-portrait",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("cutout", "portrait_matting", "binary_mask", "bg_replace", "image", "video"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Portrait-specialized BiRefNet weights tuned for human subjects, fine hair strands, and studio headshots.",
        extra_defaults={"max_resolution": 1024},
    ),
    "rmbg-1.4": VisionModelSpec(
        key="rmbg-1.4",
        task="segment",
        display_name="BRIA RMBG-1.4 (Fast Commercial-Grade Background Removal)",
        family="rmbg",
        backend="rmbg",
        repo_id="briaai/RMBG-1.4",
        license="bria-rmbg-1.4",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("cutout", "fast_matting", "binary_mask", "bg_replace", "image", "video"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Lightweight fast background removal model producing clean RGBA PNG cutouts on both images and video.",
        extra_defaults={"max_resolution": 1024},
    ),
    "sam2-hiera-large": VisionModelSpec(
        key="sam2-hiera-large",
        task="segment",
        display_name="Meta SAM 2.1 Hiera Large (Promptable Image & Video Segmentation)",
        family="sam2",
        backend="sam2",
        repo_id="facebook/sam2.1-hiera-large",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("promptable_points", "promptable_box", "auto_foreground", "video_tracking", "cutout", "binary_mask"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Flagship Meta SAM 2.1 via native Transformers Sam2Model/Sam2VideoModel; supports points, negative points, box, or auto foreground mask on images and MP4 video.",
    ),
    "sam2-hiera-base-plus": VisionModelSpec(
        key="sam2-hiera-base-plus",
        task="segment",
        display_name="Meta SAM 2.1 Hiera Base+ (Fast Image & Video Segmentation)",
        family="sam2",
        backend="sam2",
        repo_id="facebook/sam2.1-hiera-base-plus",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("promptable_points", "promptable_box", "auto_foreground", "video_tracking", "cutout", "binary_mask"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Faster SAM 2.1 Base+ checkpoint ideal for longer MP4 object tracking and rapid interactive cutouts.",
    ),
    "depth-anything-v2-large": VisionModelSpec(
        key="depth-anything-v2-large",
        task="segment",
        display_name="Depth Anything V2 Large (SOTA Monocular Depth Estimation)",
        family="depth_anything",
        backend="depth_anything",
        repo_id="depth-anything/Depth-Anything-V2-Large-hf",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("depth_map", "colormap_gray", "colormap_inferno", "colormap_turbo", "image", "video"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Native Transformers depth-estimation pipeline outputting crisp grayscale or colorized (inferno/turbo) depth maps for images or videos.",
    ),
    "depth-anything-v2-small": VisionModelSpec(
        key="depth-anything-v2-small",
        task="segment",
        display_name="Depth Anything V2 Small (Ultra-Fast Monocular Depth)",
        family="depth_anything",
        backend="depth_anything",
        repo_id="depth-anything/Depth-Anything-V2-Small-hf",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("depth_map", "fast_depth", "colormap_gray", "colormap_inferno", "colormap_turbo", "image", "video"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Ultra-fast ViT-Small Depth Anything V2 model ideal for rapid depth maps and per-frame video depth passes.",
    ),
    # =========================================================================
    # Modality 2: Image & Video Enhancement — SR & Frame Interpolation (`vision_enhance`)
    # =========================================================================
    "realesrgan-x4": VisionModelSpec(
        key="realesrgan-x4",
        task="enhance",
        display_name="Real-ESRGAN x4plus (Spandrel Tiled 4x Photo & Video SR)",
        family="realesrgan",
        backend="spandrel_sr",
        repo_id="xinntao/Real-ESRGAN",
        license="BSD-3-Clause",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("super_resolution", "4x_upscale", "tiled_inference", "alpha_preserve", "image", "video_audio_preserve"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Official RealESRGAN_x4plus.pth loaded cleanly via modern spandrel (no broken basicsr) with tiled GPU inference for both images and audio-preserving MP4 videos.",
        extra_defaults={
            "native_scale": 4,
            "weight_filename": "RealESRGAN_x4plus.pth",
            "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        },
    ),
    "realesrgan-x2": VisionModelSpec(
        key="realesrgan-x2",
        task="enhance",
        display_name="Real-ESRGAN x2plus (Spandrel Tiled 2x Photo & Video SR)",
        family="realesrgan",
        backend="spandrel_sr",
        repo_id="xinntao/Real-ESRGAN",
        license="BSD-3-Clause",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("super_resolution", "2x_upscale", "tiled_inference", "alpha_preserve", "image", "video_audio_preserve"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Official RealESRGAN_x2plus.pth loaded via spandrel for sharp, natural 2x upscaling on photos and MP4 videos.",
        extra_defaults={
            "native_scale": 2,
            "weight_filename": "RealESRGAN_x2plus.pth",
            "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        },
    ),
    "realesrgan-anime": VisionModelSpec(
        key="realesrgan-anime",
        task="enhance",
        display_name="Real-ESRGAN x4plus Anime 6B (4x Anime & Illustration SR)",
        family="realesrgan",
        backend="spandrel_sr",
        repo_id="xinntao/Real-ESRGAN",
        license="BSD-3-Clause",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("super_resolution", "4x_upscale", "anime_restoration", "tiled_inference", "alpha_preserve", "image", "video_audio_preserve"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Compact 6-block RealESRGAN_x4plus_anime_6B.pth tuned for crisp line-art, cel animation, and digital illustrations.",
        extra_defaults={
            "native_scale": 4,
            "weight_filename": "RealESRGAN_x4plus_anime_6B.pth",
            "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        },
    ),
    "swin2sr-x4": VisionModelSpec(
        key="swin2sr-x4",
        task="enhance",
        display_name="Swin2SR RealWorld x4 (Transformers Tiled Transformer SR)",
        family="swin2sr",
        backend="swin2sr",
        repo_id="caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("super_resolution", "4x_upscale", "decompression_restore", "tiled_inference", "image", "video_audio_preserve"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Native Transformers Swin2SRForImageSuperResolution trained with BSRGAN degradation for artifact-free 4x photo/video restoration.",
        extra_defaults={"native_scale": 4},
    ),
    "rife-v4.25": VisionModelSpec(
        key="rife-v4.25",
        task="enhance",
        display_name="RIFE v4.25 (AI Video Frame Interpolation 2x / 4x / 60fps)",
        family="rife",
        backend="rife",
        repo_id="hzwer/Practical-RIFE",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("frame_interpolation", "fps_2x", "fps_4x", "target_fps", "scene_cut_guard", "video_audio_preserve"),
        supported_inputs=("video",),
        default_output_format="mp4",
        notes="Official Practical-RIFE v4.25 optical-flow frame interpolation (pure PyTorch IFNet, no VapourSynth required) smoothly boosting AI/film clips to 2x/4x/60fps while preserving audio.",
        extra_defaults={
            "weight_filename": "flownet_v4.25.pkl",
            "weight_url": "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",
            "hf_fallback_repo": "Upsampler/rife-4-25",
            "hf_fallback_file": "flownet.pkl",
        },
    ),
    # =========================================================================
    # Modality 3: Talking-Head Lip-Sync (`vision_lipsync`)
    # =========================================================================
    "latentsync-1.5": VisionModelSpec(
        key="latentsync-1.5",
        task="lipsync",
        display_name="ByteDance LatentSync 1.5 (Diffusion Audio-Driven Lip-Sync)",
        family="latentsync",
        backend="latentsync",
        repo_id="ByteDance/LatentSync-1.5",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="L4",
        capabilities=("lipsync", "video_to_video", "portrait_image_to_video", "temporal_consistency", "deepcache"),
        supported_inputs=("video", "image"),
        default_output_format="mp4",
        notes="Default ByteDance LatentSync 1.5 diffusion lip-sync with temporal attention and Whisper audio conditioning. Automatically animates still portrait images into 25fps video before syncing.",
        extra_defaults={"steps": 20, "guidance_scale": 1.5},
    ),
    "musetalk-1.5": VisionModelSpec(
        key="musetalk-1.5",
        task="lipsync",
        display_name="TME Lyra Lab MuseTalk 1.5 (Real-Time Talking-Head Lip-Sync)",
        family="musetalk",
        backend="musetalk",
        repo_id="TMElyralab/MuseTalk",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("lipsync", "realtime_dubbing", "bbox_shift", "video_to_video", "portrait_image_to_video"),
        supported_inputs=("video", "image"),
        default_output_format="mp4",
        notes="High-speed MuseTalk 1.5 latent-space talking-head dubbing with configurable `bbox_shift` mouth/chin alignment. Accepts MP4 videos or still portrait images.",
        extra_defaults={"bbox_shift": 0},
    ),
    # =========================================================================
    # Demo / Offline Smoke-Test Preset
    # =========================================================================
    "demo": VisionModelSpec(
        key="demo",
        task="all",
        display_name="Built-in Vision Demo (Zero-Weight Instant Smoke Test)",
        family="demo",
        backend="demo",
        repo_id="builtin/demo",
        license="MIT",
        gated=False,
        recommended_gpu="CPU",
        min_gpu="CPU",
        capabilities=("segment", "enhance", "lipsync", "smoke_test"),
        supported_inputs=("image", "video"),
        default_output_format="png",
        notes="Zero-download smoke test for verifying Colab connectivity, uploads, downloads, and end-to-end tool roundtrips.",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "biref": "birefnet",
    "birefnet-general": "birefnet",
    "portrait": "birefnet-portrait",
    "rmbg": "rmbg-1.4",
    "rmbg14": "rmbg-1.4",
    "bria-rmbg": "rmbg-1.4",
    "sam2": "sam2-hiera-large",
    "sam2.1": "sam2-hiera-large",
    "sam2-large": "sam2-hiera-large",
    "sam2.1-large": "sam2-hiera-large",
    "sam2-base": "sam2-hiera-base-plus",
    "sam2-base-plus": "sam2-hiera-base-plus",
    "sam2.1-base-plus": "sam2-hiera-base-plus",
    "depth": "depth-anything-v2-large",
    "depth-anything": "depth-anything-v2-large",
    "depth-anything-v2": "depth-anything-v2-large",
    "depth-large": "depth-anything-v2-large",
    "depth-small": "depth-anything-v2-small",
    "esrgan": "realesrgan-x4",
    "realesrgan": "realesrgan-x4",
    "realesrgan-4x": "realesrgan-x4",
    "realesrgan-2x": "realesrgan-x2",
    "esrgan-x2": "realesrgan-x2",
    "esrgan-anime": "realesrgan-anime",
    "anime-sr": "realesrgan-anime",
    "swin2sr": "swin2sr-x4",
    "swin2sr-4x": "swin2sr-x4",
    "rife": "rife-v4.25",
    "rife4.25": "rife-v4.25",
    "rife-4.25": "rife-v4.25",
    "latentsync": "latentsync-1.5",
    "latent-sync": "latentsync-1.5",
    "musetalk": "musetalk-1.5",
    "muse-talk": "musetalk-1.5",
}


def normalize_vision_model(model: Optional[str], *, expected_task: Optional[str] = None) -> str:
    if not model or not str(model).strip():
        if expected_task == "segment":
            return DEFAULT_SEGMENT_MODEL
        if expected_task == "enhance":
            return DEFAULT_ENHANCE_MODEL
        if expected_task == "lipsync":
            return DEFAULT_LIPSYNC_MODEL
        return DEFAULT_SEGMENT_MODEL

    raw = str(model).strip().lower()
    key = MODEL_ALIASES.get(raw, raw)
    if key not in VISION_MODELS:
        valid = ", ".join(sorted(VISION_MODELS.keys()))
        raise ValueError(f"Unsupported vision model '{model}'. Valid presets: {valid}")
    spec = VISION_MODELS[key]
    if expected_task and spec.task not in {expected_task, "all"}:
        valid_task = ", ".join(sorted(k for k, v in VISION_MODELS.items() if v.task in {expected_task, "all"}))
        raise ValueError(
            f"Model '{key}' is for task '{spec.task}', not '{expected_task}'. Valid {expected_task} presets: {valid_task}"
        )
    return key


def list_models_payload(task: Optional[str] = None) -> List[Dict[str, Any]]:
    t = (task or "all").strip().lower()
    rows: List[Dict[str, Any]] = []
    for spec in VISION_MODELS.values():
        if t not in {"all", ""} and spec.task not in {t, "all"}:
            continue
        rows.append(asdict(spec))
    return rows
