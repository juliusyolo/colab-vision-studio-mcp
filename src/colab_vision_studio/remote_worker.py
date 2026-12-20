"""Remote GPU worker uploaded to Google Colab for Colab Vision & Enhance Studio.

Supports mainstream open-source vision & post-production models across 3 unified modalities:
1. Cutout, Segmentation & Depth (`segment`):
   - BiRefNet & BiRefNet-Portrait (`ZhengPeng7/BiRefNet*`, SOTA RGBA cutout)
   - BRIA RMBG-1.4 (`briaai/RMBG-1.4`, fast background removal)
   - Meta SAM 2.1 Large / Base+ (`facebook/sam2.1-hiera-*`, native Transformers image & video segmentation)
   - Depth Anything V2 Large / Small (`depth-anything/Depth-Anything-V2-*-hf`)
2. Image & Video Enhancement (`enhance`):
   - Real-ESRGAN x4 / x2 / anime (official weights loaded via modern `spandrel`, tiled GPU SR, images & audio-preserving MP4)
   - Swin2SR x4 (`caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr`, native Transformers tiled SR)
   - RIFE v4.25 (pure PyTorch IFNet optical-flow 2x/4x/60fps video frame interpolation preserving audio)
3. Talking-Head Lip-Sync (`lipsync`):
   - ByteDance LatentSync 1.5 (`ByteDance/LatentSync-1.5`)
   - TME Lyra Lab MuseTalk 1.5 (`TMElyralab/MuseTalk`)
   - Auto-converts still portrait images into matching-duration 25fps MP4 before lip-syncing.

Designed to be completely self-contained (ZERO imports from `colab_vision_studio`).
"""

from __future__ import annotations

import builtins
import gc
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_VISION_STUDIO_RESULT_JSON__:"

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}

BASE_VISION_PIP_DEPS = [
    "transformers>=4.57.3,<5.0.0",
    "accelerate>=1.3.0",
    "huggingface-hub>=0.34.0,<1.0",
    "hf_xet>=1.0.0",
    "Pillow>=10.0.0",
    "opencv-python-headless>=4.9.0",
    "einops>=0.7.0",
    "scipy>=1.11.0",
    "protobuf>=7.36.1",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    # Segment / Cutout / Depth
    "birefnet": {"task": "segment", "backend": "birefnet", "repo_id": "ZhengPeng7/BiRefNet"},
    "birefnet-portrait": {"task": "segment", "backend": "birefnet", "repo_id": "ZhengPeng7/BiRefNet-portrait"},
    "rmbg-1.4": {"task": "segment", "backend": "rmbg", "repo_id": "briaai/RMBG-1.4"},
    "sam2-hiera-large": {"task": "segment", "backend": "sam2", "repo_id": "facebook/sam2.1-hiera-large"},
    "sam2-hiera-base-plus": {"task": "segment", "backend": "sam2", "repo_id": "facebook/sam2.1-hiera-base-plus"},
    "depth-anything-v2-large": {
        "task": "segment",
        "backend": "depth_anything",
        "repo_id": "depth-anything/Depth-Anything-V2-Large-hf",
    },
    "depth-anything-v2-small": {
        "task": "segment",
        "backend": "depth_anything",
        "repo_id": "depth-anything/Depth-Anything-V2-Small-hf",
    },
    # Enhance / SR / Frame Interpolation
    "realesrgan-x4": {
        "task": "enhance",
        "backend": "spandrel_sr",
        "repo_id": "xinntao/Real-ESRGAN",
        "native_scale": 4,
        "weight_filename": "RealESRGAN_x4plus.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
    "realesrgan-x2": {
        "task": "enhance",
        "backend": "spandrel_sr",
        "repo_id": "xinntao/Real-ESRGAN",
        "native_scale": 2,
        "weight_filename": "RealESRGAN_x2plus.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
    "realesrgan-anime": {
        "task": "enhance",
        "backend": "spandrel_sr",
        "repo_id": "xinntao/Real-ESRGAN",
        "native_scale": 4,
        "weight_filename": "RealESRGAN_x4plus_anime_6B.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
    "swin2sr-x4": {
        "task": "enhance",
        "backend": "swin2sr",
        "repo_id": "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        "native_scale": 4,
    },
    "rife-v4.25": {
        "task": "enhance",
        "backend": "rife",
        "repo_id": "hzwer/Practical-RIFE",
        "weight_filename": "flownet_v4.25.pkl",
        "weight_url": "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",
        "hf_fallback_repo": "Upsampler/rife-4-25",
        "hf_fallback_file": "flownet.pkl",
    },
    # Lip-Sync
    "latentsync-1.5": {
        "task": "lipsync",
        "backend": "latentsync",
        "repo_id": "ByteDance/LatentSync-1.5",
        "git_url": "https://github.com/bytedance/LatentSync.git",
    },
    "musetalk-1.5": {
        "task": "lipsync",
        "backend": "musetalk",
        "repo_id": "TMElyralab/MuseTalk",
        "git_url": "https://github.com/TMElyralab/MuseTalk.git",
    },
    # Demo
    "demo": {"task": "all", "backend": "demo", "repo_id": "builtin/demo"},
}

# Compact 9-stop RGB LUTs for dependency-free depth colormaps
_COLORMAP_STOPS: Dict[str, List[Tuple[int, int, int]]] = {
    "inferno": [
        (0, 0, 4),
        (22, 11, 57),
        (66, 10, 104),
        (106, 23, 110),
        (147, 38, 103),
        (188, 55, 84),
        (221, 81, 58),
        (243, 118, 27),
        (252, 165, 10),
        (252, 255, 164),
    ],
    "turbo": [
        (48, 18, 59),
        (70, 107, 227),
        (40, 188, 235),
        (50, 242, 152),
        (164, 252, 60),
        (238, 207, 58),
        (251, 126, 33),
        (208, 47, 5),
        (122, 4, 3),
    ],
}


class _Heartbeat:
    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            print(f"[vision-worker] {self.label} in progress... ({int(time.time() - self._t0)}s)", flush=True)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_vision_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_vision_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _remote_root(job: Optional[Dict[str, Any]] = None) -> Path:
    raw = (
        (job.get("remote_root") if isinstance(job, dict) else None)
        or os.environ.get("COLAB_VISION_REMOTE_ROOT")
        or "/content/colab_vision_studio_worker"
    )
    p = Path(str(raw))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _snapshot_core_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for pkg in ("torch", "torchaudio", "torchvision", "transformers", "accelerate", "huggingface_hub", "tokenizers", "safetensors"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _parse_ver(ver_str: str) -> Tuple[int, ...]:
    out: List[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _pip_install(packages: List[str], *, no_deps: bool = False, keep_core: bool = True, check: bool = True) -> bool:
    before = _snapshot_core_versions()
    uv_bin = shutil.which("uv")
    constraints_path: Optional[str] = None
    extra_flags: List[str] = []
    if no_deps:
        extra_flags.append("--no-deps")
    elif keep_core:
        lines: List[str] = []
        for core_pkg in ("torch", "torchaudio", "torchvision"):
            if before.get(core_pkg):
                lines.append(f"{core_pkg}=={before[core_pkg]}")
        lines.append("transformers>=4.57.3,<5.0.0")
        lines.append("huggingface-hub>=0.34.0,<1.0")
        if lines:
            fd, constraints_path = tempfile.mkstemp(prefix="vision_constraints_", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            extra_flags.extend(["-c", constraints_path])

    print(f"[vision-worker] Installing packages: {' '.join(packages)}{' (--no-deps)' if no_deps else ''}", flush=True)
    try:
        with _Heartbeat("installing packages", interval_sec=15.0):
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + extra_flags + packages
            else:
                cmd = [sys.executable, "-m", "pip", "install", "-q"] + extra_flags + packages
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and constraints_path and not no_deps:
                plain_cmd = (
                    [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + packages
                    if uv_bin
                    else [sys.executable, "-m", "pip", "install", "-q"] + packages
                )
                proc = subprocess.run(plain_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and uv_bin:
                pip_cmd = [sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + packages
                proc = subprocess.run(pip_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            if check:
                raise RuntimeError(f"Package installation failed:\n{proc.stderr[-1500:]}")
            print(f"[vision-worker] Optional package install failed (continuing): {proc.stderr[-300:]}", flush=True)
            return False
    finally:
        if constraints_path:
            try:
                os.unlink(constraints_path)
            except OSError:
                pass

    importlib.invalidate_caches()
    after = _snapshot_core_versions()
    changed = [k for k in ("transformers", "accelerate", "huggingface_hub") if before.get(k) != after.get(k)]
    if changed:
        print(f"[vision-worker] Core packages updated ({', '.join(changed)}); refreshing in-process modules...", flush=True)
        # Never purge Rust PyO3 extensions (safetensors, tokenizers) as PyO3 cannot re-init in-process
        _purge_modules(("transformers", "accelerate", "huggingface_hub", "peft"))
    return True


def _ensure_base_deps() -> None:
    state = getattr(builtins, "__colab_vision_deps_state__", None)
    if state is None:
        state = {"base": False}
        setattr(builtins, "__colab_vision_deps_state__", state)

    if not state["base"]:
        missing = any(
            importlib.util.find_spec(pkg) is None
            for pkg in ("transformers", "accelerate", "PIL", "cv2", "einops", "scipy", "google.protobuf")
        )
        if not missing:
            try:
                if _parse_ver(importlib.metadata.version("protobuf")) < (7, 36, 1):
                    missing = True
                tf_ver = _parse_ver(importlib.metadata.version("transformers"))
                if tf_ver < (4, 57, 3) or tf_ver >= (5, 0, 0):
                    missing = True
            except Exception:
                pass
        if missing:
            _pip_install(BASE_VISION_PIP_DEPS, keep_core=True)
            _purge_modules(("transformers", "accelerate", "huggingface_hub", "google.protobuf"))
        state["base"] = True


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(min_free_gb: float = 35.0, keep_substr: str = "") -> None:
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return
    candidates = [
        p for p in hub_dir.glob("models--*")
        if not (keep_substr and keep_substr.lower() in p.name.lower())
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(f"[vision-worker] Low disk ({free_gb:.1f} GB < {min_free_gb:.0f} GB); pruning {victim}", flush=True)
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue
    if free_gb < min_free_gb:
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_cc": None,
        "bf16_supported": False,
        "system_ram_gb": None,
        "disk_free_gb": None,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "cached_models": list(_get_cache().keys()),
    }
    try:
        du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
        info["disk_free_gb"] = round(du.free / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    info["system_ram_gb"] = round(int(line.split()[1]) / (1024**2), 2)
                    break
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


def _resolve_dtype(dtype_arg: str, rt: Dict[str, Any]):
    import torch  # type: ignore

    choice = (dtype_arg or "auto").strip().lower()
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if choice == "float16":
        return torch.float16, "float16"
    if choice == "float32":
        return torch.float32, "float32"
    if not rt.get("cuda_available"):
        return torch.float32, "float32"
    if rt.get("bf16_supported"):
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def _set_seed(seed: Optional[int]) -> int:
    s = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    random.seed(s)
    try:
        import numpy as np  # type: ignore

        np.random.seed(s % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


def _is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def _download_file(url: str, dest: Path, label: str = "downloading weights") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[vision-worker] Downloading {url} -> {dest}", flush=True)
    with _Heartbeat(label, interval_sec=15.0):
        req = urllib.request.Request(url, headers={"User-Agent": "colab-vision-studio/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
    if not tmp.is_file() or tmp.stat().st_size < 1024:
        raise RuntimeError(f"Downloaded weight file is unexpectedly empty: {url}")
    os.replace(tmp, dest)
    return dest


def _parse_bg_color(bg_color: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not bg_color:
        return None
    s = str(bg_color).strip().lower()
    if s in {"", "transparent", "none", "alpha"}:
        return None
    named = {
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
        "red": (255, 0, 0),
        "gray": (128, 128, 128),
        "grey": (128, 128, 128),
    }
    if s in named:
        return named[s]
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    raise ValueError(f"Unsupported bg_color '{bg_color}'. Use 'transparent', 'white', 'black', 'green', or '#RRGGBB'.")


def _apply_mask_to_pil(
    rgb_img: Any,
    mask_u8: Any,
    *,
    return_mask: bool = False,
    invert_mask: bool = False,
    bg_color: Optional[str] = None,
    force_rgb: bool = False,
) -> Any:
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    mask = np.asarray(mask_u8, dtype=np.uint8)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.shape[:2] != (rgb_img.height, rgb_img.width):
        mask = np.asarray(Image.fromarray(mask, mode="L").resize(rgb_img.size, Image.BILINEAR), dtype=np.uint8)
    if invert_mask:
        mask = 255 - mask

    if return_mask:
        return Image.fromarray(mask, mode="L").convert("RGB" if force_rgb else "L")

    bg_rgb = _parse_bg_color(bg_color)
    if bg_rgb is None and force_rgb:
        bg_rgb = (0, 0, 0)

    if bg_rgb is not None:
        fg = np.asarray(rgb_img.convert("RGB"), dtype=np.float32)
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        bg = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
        comp = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        return Image.fromarray(comp, mode="RGB")

    out = rgb_img.convert("RGBA")
    out.putalpha(Image.fromarray(mask, mode="L"))
    return out


def _colorize_depth(depth_arr: Any, colormap: str = "gray") -> Any:
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    d = np.asarray(depth_arr, dtype=np.float32)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    d_min, d_max = float(d.min()), float(d.max())
    norm = (d - d_min) / max(1e-8, d_max - d_min)
    cmap = (colormap or "gray").strip().lower()
    if cmap == "gray":
        u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L")

    stops = _COLORMAP_STOPS.get(cmap, _COLORMAP_STOPS["inferno"])
    lut = np.asarray(stops, dtype=np.float32)
    idx_f = np.clip(norm, 0.0, 1.0) * (len(stops) - 1)
    lo = np.floor(idx_f).astype(np.int32)
    hi = np.minimum(lo + 1, len(stops) - 1)
    frac = (idx_f - lo)[:, :, None]
    rgb = np.clip(lut[lo] * (1.0 - frac) + lut[hi] * frac, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _save_pil_image(img: Any, output_path: str, output_format: Optional[str] = None) -> str:
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = (f".{output_format.strip().lower().lstrip('.')}" if output_format else out_p.suffix.lower()) or ".png"
    if ext == ".jpeg":
        ext = ".jpg"
    if ext not in {".png", ".jpg", ".webp"}:
        ext = ".png"
    if out_p.suffix.lower() != ext:
        out_p = out_p.with_suffix(ext)

    if ext == ".jpg":
        img.convert("RGB").save(str(out_p), format="JPEG", quality=95)
    elif ext == ".webp":
        img.save(str(out_p), format="WEBP", quality=95)
    else:
        img.save(str(out_p), format="PNG")
    return str(out_p)


def _probe_video_info(video_path: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {"width": 0, "height": 0, "fps": 25.0, "frame_count": 0, "duration": 0.0, "has_audio": False}
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", video_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                data = json.loads(proc.stdout)
                for st in data.get("streams") or []:
                    if st.get("codec_type") == "video" and not info["width"]:
                        info["width"] = int(st.get("width") or 0)
                        info["height"] = int(st.get("height") or 0)
                        rate = str(st.get("r_frame_rate") or st.get("avg_frame_rate") or "25/1")
                        if "/" in rate:
                            n, d = rate.split("/", 1)
                            info["fps"] = float(n) / max(1.0, float(d))
                        else:
                            info["fps"] = float(rate)
                        if st.get("nb_frames") and str(st["nb_frames"]).isdigit():
                            info["frame_count"] = int(st["nb_frames"])
                    elif st.get("codec_type") == "audio":
                        info["has_audio"] = True
                fmt = data.get("format") or {}
                if fmt.get("duration"):
                    info["duration"] = float(fmt["duration"])
            except Exception:
                pass
    if info["width"] == 0:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                info["fps"] = fps if fps > 0 else 25.0
                info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
        except Exception:
            pass
    return info


def _probe_audio_duration(audio_path: str) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                val = float(proc.stdout.strip())
                if val > 0:
                    return val
            except Exception:
                pass
    try:
        import wave

        with wave.open(audio_path, "rb") as wf:
            dur = wf.getnframes() / max(1, wf.getframerate())
            if dur > 0:
                return float(dur)
    except Exception:
        pass
    return 3.0


def _image_to_video_25fps(image_path: str, audio_path: str, out_mp4: str, fps: int = 25) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("`ffmpeg` is required to convert a portrait image to MP4 for lip-sync.")
    dur = max(0.5, _probe_audio_duration(audio_path) + 0.1)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-loop", "1", "-framerate", str(fps), "-i", image_path,
        "-t", f"{dur:.3f}",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
        out_mp4,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not os.path.isfile(out_mp4):
        raise RuntimeError(f"Failed converting portrait image to 25fps MP4:\n{proc.stderr[-800:]}")
    return out_mp4


def _encode_frames_to_mp4(
    frame_iter: Iterator[Any],
    width: int,
    height: int,
    fps: float,
    output_path: str,
    *,
    crf: int = 18,
    audio_source: Optional[str] = None,
) -> Tuple[str, int, int, int]:
    """Stream RGB uint8 numpy frames directly into ffmpeg H.264 MP4, optionally preserving audio."""
    import numpy as np  # type: ignore

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("`ffmpeg` is required to encode MP4 video outputs.")

    out_p = Path(output_path)
    if out_p.suffix.lower() != ".mp4":
        out_p = out_p.with_suffix(".mp4")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    enc_w = width - (width % 2)
    enc_h = height - (height % 2)
    if enc_w <= 0 or enc_h <= 0:
        raise ValueError(f"Invalid video dimensions: {width}x{height}")

    has_audio = bool(audio_source and _probe_video_info(audio_source).get("has_audio"))
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{enc_w}x{enc_h}", "-r", f"{fps:.4f}",
        "-i", "pipe:0",
    ]
    if has_audio and audio_source:
        cmd.extend(["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_p),
    ])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        for frame in frame_iter:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.shape[0] != enc_h or arr.shape[1] != enc_w:
                arr = arr[:enc_h, :enc_w, :]
            proc.stdin.write(np.ascontiguousarray(arr).tobytes())
            written += 1
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0 or not out_p.is_file():
        raise RuntimeError(f"ffmpeg video encoding failed (rc={rc}): {stderr_bytes.decode('utf-8', 'replace')[-800:]}")
    return str(out_p), enc_w, enc_h, written


# =============================================================================
# Pure-Stdlib Minimal PNG & Demo Writers (Zero Dependencies for Demo Smoke Test)
# =============================================================================
def _read_png_size_stdlib(path: str) -> Tuple[int, int]:
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(24)
        if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            w, h = struct.unpack("!II", hdr[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass
    return 64, 64


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def _write_stdlib_rgba_png(path: str, width: int = 64, height: int = 64, *, alpha_circle: bool = True) -> Tuple[str, int, int]:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() not in {".png", ".webp", ".jpg"}:
        out_p = out_p.with_suffix(".png")
    rows = bytearray()
    cx, cy, r2 = width / 2.0, height / 2.0, (min(width, height) * 0.38) ** 2
    for y in range(height):
        rows.append(0)
        for x in range(width):
            inside = ((x - cx) ** 2 + (y - cy) ** 2) <= r2
            r = int(255 * x / max(1, width - 1))
            g = int(255 * y / max(1, height - 1))
            b = 180
            a = 255 if (not alpha_circle or inside) else 0
            rows.extend((r, g, b, a))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + _png_chunk(b"IEND", b"")
    )
    out_p.write_bytes(png)
    return str(out_p), width, height


def _write_demo_mp4(path: str, video_path: Optional[str] = None, audio_path: Optional[str] = None) -> Tuple[str, int, int, float]:
    out_p = Path(path)
    if out_p.suffix.lower() != ".mp4":
        out_p = out_p.with_suffix(".mp4")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and video_path and os.path.isfile(video_path):
        if _is_video_file(video_path):
            cmd = [ffmpeg, "-y", "-v", "error", "-i", video_path]
            if audio_path and os.path.isfile(audio_path):
                cmd.extend(["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"])
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_p)])
        else:
            dur = _probe_audio_duration(audio_path) if (audio_path and os.path.isfile(audio_path)) else 1.0
            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-loop", "1", "-framerate", "25", "-i", video_path,
            ]
            if audio_path and os.path.isfile(audio_path):
                cmd.extend(["-i", audio_path, "-c:a", "aac", "-shortest"])
            cmd.extend([
                "-t", f"{max(0.5, min(dur, 5.0)):.2f}",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                str(out_p),
            ])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 128:
            vi = _probe_video_info(str(out_p))
            return str(out_p), vi.get("width") or 64, vi.get("height") or 64, round(vi.get("duration") or 1.0, 3)

    # Pure-stdlib synthetic MP4 container fallback for headless/no-ffmpeg environments
    ftyp = struct.pack("!I4sI4s4s", 20, b"ftyp", 0, b"isom", b"mp42")
    mdat_body = b"COLAB_VISION_STUDIO_DEMO_MP4" * 64
    mdat = struct.pack("!I4s", 8 + len(mdat_body), b"mdat") + mdat_body
    out_p.write_bytes(ftyp + mdat)
    return str(out_p), 64, 64, 1.0


# =============================================================================
# Pure PyTorch RIFE v4.25 Architecture (Official Practical-RIFE / vs-rife v4.25)
# =============================================================================
def _build_rife_v425_modules(weight_path: Path, device: Any, dtype: Any):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    def _warp(ten_input: Any, ten_flow: Any, ten_flow_div: Any, backwarp_grid: Any) -> Any:
        orig_dtype = ten_input.dtype
        ten_in_f = ten_input.to(torch.float32)
        ten_fl_f = ten_flow.to(torch.float32)
        flow_norm = torch.cat([ten_fl_f[:, 0:1] / ten_flow_div[0], ten_fl_f[:, 1:2] / ten_flow_div[1]], dim=1)
        g = (backwarp_grid + flow_norm).permute(0, 2, 3, 1)
        return F.grid_sample(
            input=ten_in_f, grid=g, mode="bilinear", padding_mode="border", align_corners=True
        ).to(orig_dtype)

    def _conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1):
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, bias=True),
            nn.LeakyReLU(0.2, True),
        )

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: Any) -> Any:
            x = x.clamp(0.0, 1.0)
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c: int, dilation: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: Any) -> Any:
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes: int, c: int = 64) -> None:
            super().__init__()
            self.conv0 = nn.Sequential(_conv(in_planes, c // 2, 3, 2, 1), _conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*(ResConv(c) for _ in range(8)))
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x: Any, flow: Any = None, scale: float = 1.0) -> Tuple[Any, Any, Any]:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
                x = torch.cat((x, flow), dim=1)
            feat = self.convblock(self.conv0(x))
            tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNetV425(nn.Module):
        def __init__(self, scale: float = 1.0) -> None:
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self.scale_list = [16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale]

        def forward(
            self, img0: Any, img1: Any, timestep: Any, ten_flow_div: Any, backwarp_grid: Any, f0: Any, f1: Any
        ) -> Any:
            img0 = img0.clamp(0.0, 1.0)
            img1 = img1.clamp(0.0, 1.0)
            warped_img0, warped_img1 = img0, img1
            flow = None
            mask = None
            feat = None
            blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)
            for i, blk in enumerate(blocks):
                if flow is None:
                    flow, mask, feat = blk(
                        torch.cat((img0, img1, f0, f1, timestep), dim=1), None, scale=self.scale_list[i]
                    )
                else:
                    wf0 = _warp(f0, flow[:, :2], ten_flow_div, backwarp_grid)
                    wf1 = _warp(f1, flow[:, 2:4], ten_flow_div, backwarp_grid)
                    fd, m0, feat = blk(
                        torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), dim=1),
                        flow,
                        scale=self.scale_list[i],
                    )
                    mask = m0
                    flow = flow + fd
                warped_img0 = _warp(img0, flow[:, :2], ten_flow_div, backwarp_grid)
                warped_img1 = _warp(img1, flow[:, 2:4], ten_flow_div, backwarp_grid)
            mask = torch.sigmoid(mask)
            return warped_img0 * mask + warped_img1 * (1.0 - mask)

    raw_sd = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}
    flownet = IFNetV425(scale=1.0)
    flownet.load_state_dict(sd, strict=False)
    flownet.eval().to(device=device, dtype=dtype)
    return flownet


# =============================================================================
# Tiled Super-Resolution Helper (Works for both Spandrel & Swin2SR)
# =============================================================================
def _tiled_sr_rgb(
    img_rgb_u8: Any,
    *,
    infer_tile_fn: Any,
    native_scale: int,
    tile_size: int = 512,
    tile_pad: int = 32,
) -> Any:
    import numpy as np  # type: ignore

    h, w, _ = img_rgb_u8.shape
    out_h, out_w = h * native_scale, w * native_scale
    if h <= tile_size and w <= tile_size:
        res = infer_tile_fn(img_rgb_u8)
        return res[:out_h, :out_w, :]

    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)
    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = ofs_x
            in_x1 = min(ofs_x + tile_size, w)
            in_y0 = ofs_y
            in_y1 = min(ofs_y + tile_size, h)

            pad_x0 = max(in_x0 - tile_pad, 0)
            pad_x1 = min(in_x1 + tile_pad, w)
            pad_y0 = max(in_y0 - tile_pad, 0)
            pad_y1 = min(in_y1 + tile_pad, h)

            tile_in = img_rgb_u8[pad_y0:pad_y1, pad_x0:pad_x1, :]
            tile_out = infer_tile_fn(tile_in)

            crop_x0 = (in_x0 - pad_x0) * native_scale
            crop_x1 = (in_x1 - pad_x0) * native_scale
            crop_y0 = (in_y0 - pad_y0) * native_scale
            crop_y1 = (in_y1 - pad_y0) * native_scale

            output[
                in_y0 * native_scale : in_y1 * native_scale,
                in_x0 * native_scale : in_x1 * native_scale,
                :,
            ] = tile_out[crop_y0:crop_y1, crop_x0:crop_x1, :]
    return output


# =============================================================================
# Modality 1: Cutout, Segmentation & Depth (`segment`)
# =============================================================================
def _run_segment(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "birefnet")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    media_path = str(job["media_path"])
    output_path = str(job["output_path"])
    output_format = params.get("output_format")
    return_mask = bool(params.get("return_mask", False))
    invert_mask = bool(params.get("invert_mask", False))
    bg_color = params.get("bg_color")
    colormap = str(params.get("colormap") or "gray").lower()
    max_resolution = int(params.get("max_resolution") or 1024)
    reload_model = bool(job.get("reload_model", False))
    is_video = _is_video_file(media_path)

    if spec["backend"] == "demo":
        if is_video:
            saved, w, h, _dur = _write_demo_mp4(output_path, video_path=media_path)
            return {
                "ok": True, "model": "demo", "output_path": saved, "width": w, "height": h,
                "frame_count": 25, "fps": 25.0, "cache_hit": True,
                "elapsed_seconds": round(time.time() - t0, 3), "runtime": rt, "metadata": {"backend": "demo"},
            }
        try:
            import numpy as np  # type: ignore
            from PIL import Image  # type: ignore

            img = Image.open(media_path).convert("RGB")
            yy, xx = np.ogrid[: img.height, : img.width]
            cy, cx = img.height / 2.0, img.width / 2.0
            r2 = (min(img.width, img.height) * 0.4) ** 2
            mask = np.where((xx - cx) ** 2 + (yy - cy) ** 2 <= r2, 255, 0).astype(np.uint8)
            out_img = _apply_mask_to_pil(img, mask, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color)
            saved = _save_pil_image(out_img, output_path, output_format=output_format)
            w, h = out_img.size
        except Exception:
            iw, ih = _read_png_size_stdlib(media_path)
            saved, w, h = _write_stdlib_rgba_png(output_path, iw, ih, alpha_circle=True)
        return {
            "ok": True, "model": "demo", "output_path": saved, "width": w, "height": h,
            "cache_hit": True, "elapsed_seconds": round(time.time() - t0, 3), "runtime": rt,
            "metadata": {"backend": "demo", "return_mask": return_mask, "bg_color": bg_color},
        }

    _ensure_base_deps()
    backend = spec["backend"]
    repo_id = str(spec["repo_id"])
    _ensure_disk_headroom(min_free_gb=30.0, keep_substr=repo_id.replace("/", "--"))

    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore

    device = "cuda" if rt.get("cuda_available") else "cpu"
    tok = os.environ.get("HF_TOKEN") or None
    cache = _get_cache()
    cache_key = f"seg|{model_key}|{repo_id}|{'vid' if (backend == 'sam2' and is_video) else 'img'}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    meta: Dict[str, Any] = {"backend": backend, "repo_id": repo_id, "is_video": is_video}

    # --- BiRefNet / BiRefNet-Portrait ---
    if backend == "birefnet":
        missing = [p for p in ("timm", "kornia", "einops") if importlib.util.find_spec(p) is None]
        if missing:
            _pip_install(missing, keep_core=True)
        from torchvision import transforms  # type: ignore
        from transformers import AutoModelForImageSegmentation  # type: ignore

        use_fp16 = device == "cuda"
        if cache_hit:
            model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kw: Dict[str, Any] = {"trust_remote_code": True}
                if tok:
                    kw["token"] = tok
                model = AutoModelForImageSegmentation.from_pretrained(repo_id, **kw).to(device).eval()
                if use_fp16:
                    model = model.half()
                cache[cache_key] = model

        res = max(256, (max_resolution // 32) * 32)
        tfm = transforms.Compose([
            transforms.Resize((res, res)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        def _predict_birefnet(pil_rgb: Any) -> Any:
            inp = tfm(pil_rgb).unsqueeze(0).to(device)
            if use_fp16:
                inp = inp.half()
            with torch.inference_mode():
                out = model(inp)
                pred = out[-1] if isinstance(out, (list, tuple)) else out
                mask_f = pred.float().sigmoid()[0].squeeze().cpu().numpy()
            return np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)

        meta.update({"resolution": res, "return_mask": return_mask, "bg_color": bg_color})
        if not is_video:
            img = Image.open(media_path).convert("RGB")
            with _Heartbeat(f"segmenting with {model_key}"):
                mask_u8 = _predict_birefnet(img)
            out_img = _apply_mask_to_pil(img, mask_u8, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color)
            saved = _save_pil_image(out_img, output_path, output_format=output_format)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": out_img.width, "height": out_img.height,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        vi = _probe_video_info(media_path)
        cap = cv2.VideoCapture(media_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open input video: {media_path}")

        def _gen_frames() -> Iterator[Any]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    mask_u8 = _predict_birefnet(pil_rgb)
                    out_pil = _apply_mask_to_pil(
                        pil_rgb, mask_u8, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color, force_rgb=True
                    )
                    yield np.asarray(out_pil, dtype=np.uint8)
            finally:
                cap.release()

        with _Heartbeat(f"segmenting video with {model_key}"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_frames(), vi["width"], vi["height"], vi["fps"], output_path, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    # --- BRIA RMBG-1.4 ---
    if backend == "rmbg":
        import torch.nn.functional as F  # type: ignore
        from transformers import AutoModelForImageSegmentation  # type: ignore

        if cache_hit:
            model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kw = {"trust_remote_code": True}
                if tok:
                    kw["token"] = tok
                model = AutoModelForImageSegmentation.from_pretrained(repo_id, **kw).to(device).eval()
                cache[cache_key] = model

        res = max(256, (max_resolution // 32) * 32)

        def _predict_rmbg(pil_rgb: Any) -> Any:
            arr = np.asarray(pil_rgb, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            tensor = F.interpolate(tensor, size=(res, res), mode="bilinear", align_corners=False)
            tensor = tensor - 0.5
            with torch.inference_mode():
                res_out = model(tensor)
                pred = res_out[0][0] if isinstance(res_out, (list, tuple)) else res_out
                pred = F.interpolate(pred, size=(pil_rgb.height, pil_rgb.width), mode="bilinear", align_corners=False)
                ma, mi = pred.max(), pred.min()
                pred = (pred - mi) / (ma - mi + 1e-8)
                mask_f = pred[0, 0].float().cpu().numpy()
            return np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)

        meta.update({"resolution": res, "return_mask": return_mask, "bg_color": bg_color})
        if not is_video:
            img = Image.open(media_path).convert("RGB")
            with _Heartbeat(f"segmenting with {model_key}"):
                mask_u8 = _predict_rmbg(img)
            out_img = _apply_mask_to_pil(img, mask_u8, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color)
            saved = _save_pil_image(out_img, output_path, output_format=output_format)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": out_img.width, "height": out_img.height,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        vi = _probe_video_info(media_path)
        cap = cv2.VideoCapture(media_path)

        def _gen_rmbg_frames() -> Iterator[Any]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    mask_u8 = _predict_rmbg(pil_rgb)
                    out_pil = _apply_mask_to_pil(
                        pil_rgb, mask_u8, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color, force_rgb=True
                    )
                    yield np.asarray(out_pil, dtype=np.uint8)
            finally:
                cap.release()

        with _Heartbeat(f"segmenting video with {model_key}"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_rmbg_frames(), vi["width"], vi["height"], vi["fps"], output_path, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    # --- Meta SAM 2.1 (Native Transformers Sam2Model & Sam2VideoModel) ---
    if backend == "sam2":
        points = params.get("points")
        point_labels = params.get("point_labels")
        box = params.get("box")
        torch_dtype, dtype_label = _resolve_dtype("auto", rt)
        meta.update({"dtype": dtype_label, "return_mask": return_mask, "bg_color": bg_color})

        if not is_video:
            from transformers import Sam2Model, Sam2Processor  # type: ignore

            if cache_hit:
                sam_model, sam_proc = cache[cache_key]
            else:
                with _Heartbeat(f"loading {model_key}"):
                    kw = {"token": tok} if tok else {}
                    sam_model = Sam2Model.from_pretrained(repo_id, **kw).to(device).eval()
                    sam_proc = Sam2Processor.from_pretrained(repo_id, **kw)
                    cache[cache_key] = (sam_model, sam_proc)

            img = Image.open(media_path).convert("RGB")
            proc_kw: Dict[str, Any] = {"images": img, "return_tensors": "pt"}
            if points:
                pts = [[float(p[0]), float(p[1])] for p in points]
                lbls = [int(point_labels[i]) if (point_labels and i < len(point_labels)) else 1 for i in range(len(pts))]
                proc_kw["input_points"] = [[pts]]
                proc_kw["input_labels"] = [[lbls]]
            if box:
                proc_kw["input_boxes"] = [[[float(c) for c in box]]]
            if not points and not box:
                proc_kw["input_points"] = [[[[img.width / 2.0, img.height / 2.0]]]]
                proc_kw["input_labels"] = [[[1]]]
                meta["prompt_mode"] = "auto_center_point"

            inputs = sam_proc(**proc_kw).to(device)
            with _Heartbeat(f"segmenting image with {model_key}"), torch.inference_mode():
                outputs = sam_model(**inputs)

            post_masks = sam_proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
            scores = outputs.iou_scores.squeeze().detach().cpu().numpy()
            best_idx = int(np.argmax(scores)) if scores.ndim > 0 else 0
            best_mask = post_masks[0, best_idx].numpy()
            mask_u8 = (best_mask > 0).astype(np.uint8) * 255

            out_img = _apply_mask_to_pil(img, mask_u8, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color)
            saved = _save_pil_image(out_img, output_path, output_format=output_format)
            meta["best_iou_score"] = float(scores[best_idx]) if scores.ndim > 0 else float(scores)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": out_img.width, "height": out_img.height,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        # Video tracking with native Transformers Sam2VideoModel
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # type: ignore

        if cache_hit:
            vid_model, vid_proc = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key} video tracker"):
                kw = {"token": tok} if tok else {}
                vid_model = Sam2VideoModel.from_pretrained(repo_id, **kw).to(device, dtype=torch_dtype).eval()
                vid_proc = Sam2VideoProcessor.from_pretrained(repo_id, **kw)
                cache[cache_key] = (vid_model, vid_proc)

        vi = _probe_video_info(media_path)
        cap = cv2.VideoCapture(media_path)
        frames_pil: List[Any] = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_pil.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        finally:
            cap.release()
        if not frames_pil:
            raise RuntimeError(f"No video frames decoded from {media_path}")

        w0, h0 = frames_pil[0].size
        with _Heartbeat(f"tracking video with {model_key}"), torch.inference_mode():
            session = vid_proc.init_video_session(
                video=frames_pil,
                inference_device=device,
                torch_dtype=torch_dtype,
            )
            add_kw: Dict[str, Any] = {"inference_session": session, "frame_idx": 0, "obj_ids": 1}
            if points:
                pts = [[float(p[0]), float(p[1])] for p in points]
                lbls = [int(point_labels[i]) if (point_labels and i < len(point_labels)) else 1 for i in range(len(pts))]
                add_kw["input_points"] = [[pts]]
                add_kw["input_labels"] = [[lbls]]
            if box:
                add_kw["input_boxes"] = [[[float(c) for c in box]]]
            if not points and not box:
                add_kw["input_points"] = [[[[w0 / 2.0, h0 / 2.0]]]]
                add_kw["input_labels"] = [[[1]]]
                meta["prompt_mode"] = "auto_center_point"

            vid_proc.add_inputs_to_inference_session(**add_kw)
            _ = vid_model(inference_session=session, frame_idx=0)

            frame_masks: Dict[int, Any] = {}
            for sam_out in vid_model.propagate_in_video_iterator(session):
                pm = vid_proc.post_process_masks(
                    [sam_out.pred_masks], original_sizes=[[h0, w0]], binarize=True
                )[0]
                m = (pm[0, 0].cpu().numpy() > 0).astype(np.uint8) * 255
                frame_masks[int(sam_out.frame_idx)] = m

        def _gen_sam2_frames() -> Iterator[Any]:
            empty_mask = np.zeros((h0, w0), dtype=np.uint8)
            for idx, pil_rgb in enumerate(frames_pil):
                m = frame_masks.get(idx, empty_mask)
                out_pil = _apply_mask_to_pil(
                    pil_rgb, m, return_mask=return_mask, invert_mask=invert_mask, bg_color=bg_color, force_rgb=True
                )
                yield np.asarray(out_pil, dtype=np.uint8)

        saved, ew, eh, nframes = _encode_frames_to_mp4(
            _gen_sam2_frames(), w0, h0, vi["fps"], output_path, audio_source=media_path
        )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    # --- Depth Anything V2 (Native Transformers depth-estimation pipeline) ---
    if backend == "depth_anything":
        from transformers import pipeline as hf_pipeline  # type: ignore

        if cache_hit:
            dpipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kw = {"token": tok} if tok else {}
                dpipe = hf_pipeline("depth-estimation", model=repo_id, device=0 if device == "cuda" else -1, **kw)
                cache[cache_key] = dpipe

        def _predict_depth_img(pil_rgb: Any) -> Any:
            out = dpipe(pil_rgb)
            pred = out.get("predicted_depth")
            if pred is not None:
                arr = pred.detach().cpu().float().numpy() if hasattr(pred, "detach") else np.asarray(pred, dtype=np.float32)
                arr = np.squeeze(arr)
                if arr.shape[:2] != (pil_rgb.height, pil_rgb.width):
                    arr = cv2.resize(arr, (pil_rgb.width, pil_rgb.height), interpolation=cv2.INTER_CUBIC)
            else:
                arr = np.asarray(out["depth"].resize(pil_rgb.size, Image.BILINEAR), dtype=np.float32)
            if invert_mask:
                arr = arr.max() - arr
            return _colorize_depth(arr, colormap=colormap)

        meta["colormap"] = colormap
        if not is_video:
            img = Image.open(media_path).convert("RGB")
            with _Heartbeat(f"estimating depth with {model_key}"):
                depth_pil = _predict_depth_img(img)
            saved = _save_pil_image(depth_pil, output_path, output_format=output_format)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": depth_pil.width, "height": depth_pil.height,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        vi = _probe_video_info(media_path)
        cap = cv2.VideoCapture(media_path)

        def _gen_depth_frames() -> Iterator[Any]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    depth_pil = _predict_depth_img(pil_rgb).convert("RGB")
                    yield np.asarray(depth_pil, dtype=np.uint8)
            finally:
                cap.release()

        with _Heartbeat(f"estimating video depth with {model_key}"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_depth_frames(), vi["width"], vi["height"], vi["fps"], output_path, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    raise ValueError(f"Unsupported segmentation backend: {backend}")


# =============================================================================
# Modality 2: Image & Video Enhancement — Super-Resolution & RIFE (`enhance`)
# =============================================================================
def _run_enhance(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "realesrgan-x4")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    media_path = str(job["media_path"])
    output_path = str(job["output_path"])
    output_format = params.get("output_format")
    req_scale = params.get("scale")
    tile_size = max(256, min(1024, int(params.get("tile_size") or 512)))
    tile_pad = max(0, min(128, int(params.get("tile_pad") if params.get("tile_pad") is not None else 32)))
    crf = max(0, min(51, int(params.get("crf") if params.get("crf") is not None else 18)))
    reload_model = bool(job.get("reload_model", False))
    is_video = _is_video_file(media_path)

    if spec["backend"] == "demo":
        scale = float(req_scale or 2.0)
        if is_video:
            saved, w, h, _dur = _write_demo_mp4(output_path, video_path=media_path)
            return {
                "ok": True, "model": "demo", "output_path": saved,
                "width": w, "height": h, "input_width": w, "input_height": h,
                "frame_count": 25, "fps": 50.0, "cache_hit": True,
                "elapsed_seconds": round(time.time() - t0, 3), "runtime": rt, "metadata": {"backend": "demo"},
            }
        try:
            from PIL import Image  # type: ignore

            img = Image.open(media_path)
            iw, ih = img.size
            nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            up = img.resize((nw, nh), Image.LANCZOS)
            saved = _save_pil_image(up, output_path, output_format=output_format)
        except Exception:
            iw, ih = _read_png_size_stdlib(media_path)
            nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            saved, nw, nh = _write_stdlib_rgba_png(output_path, nw, nh, alpha_circle=False)
        return {
            "ok": True, "model": "demo", "output_path": saved,
            "width": nw, "height": nh, "input_width": iw, "input_height": ih,
            "cache_hit": True, "elapsed_seconds": round(time.time() - t0, 3), "runtime": rt,
            "metadata": {"backend": "demo", "scale": scale},
        }

    _ensure_base_deps()
    backend = spec["backend"]
    _ensure_disk_headroom(min_free_gb=30.0)

    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore

    device = torch.device("cuda" if rt.get("cuda_available") else "cpu")
    cache = _get_cache()
    cache_key = f"enh|{model_key}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    # --- Real-ESRGAN via modern `spandrel` (NO broken basicsr!) ---
    if backend == "spandrel_sr":
        if importlib.util.find_spec("spandrel") is None:
            _pip_install(["spandrel>=0.4.2"], keep_core=True)
        import spandrel  # type: ignore

        weight_path = _remote_root(job) / "weights" / str(spec["weight_filename"])
        _download_file(str(spec["weight_url"]), weight_path, label=f"downloading {model_key} weights")

        if cache_hit:
            model_desc = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key} via spandrel"):
                model_desc = spandrel.ModelLoader(device=device).load_from_file(str(weight_path))
                model_desc.eval()
                if device.type == "cuda" and getattr(model_desc, "supports_half", False):
                    model_desc.model.half()
                cache[cache_key] = model_desc

        native_scale = int(getattr(model_desc, "scale", spec.get("native_scale", 4)))
        use_half = device.type == "cuda" and getattr(model_desc, "supports_half", False)
        out_scale = float(req_scale) if req_scale is not None else float(native_scale)

        def _infer_tile_spandrel(tile_rgb_u8: Any) -> Any:
            t = torch.from_numpy(np.ascontiguousarray(tile_rgb_u8)).permute(2, 0, 1).unsqueeze(0).to(device)
            t = t.half().div_(255.0) if use_half else t.float().div_(255.0)
            with torch.inference_mode():
                out = model_desc(t).float().clamp_(0.0, 1.0)
            return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

        meta = {
            "backend": "spandrel_sr",
            "weight_file": weight_path.name,
            "native_scale": native_scale,
            "scale": out_scale,
            "tile_size": tile_size,
            "tile_pad": tile_pad,
        }

        if not is_video:
            pil_in = Image.open(media_path)
            iw, ih = pil_in.size
            has_alpha = pil_in.mode in {"RGBA", "LA"} or ("transparency" in pil_in.info)
            alpha_band = pil_in.convert("RGBA").split()[3] if has_alpha else None
            rgb_u8 = np.asarray(pil_in.convert("RGB"), dtype=np.uint8)
            with _Heartbeat(f"upscaling image with {model_key}"):
                sr_u8 = _tiled_sr_rgb(
                    rgb_u8, infer_tile_fn=_infer_tile_spandrel, native_scale=native_scale, tile_size=tile_size, tile_pad=tile_pad
                )
            out_pil = Image.fromarray(sr_u8, mode="RGB")
            target_w, target_h = max(1, int(round(iw * out_scale))), max(1, int(round(ih * out_scale)))
            if out_pil.size != (target_w, target_h):
                out_pil = out_pil.resize((target_w, target_h), Image.LANCZOS)
            if alpha_band is not None:
                out_pil = out_pil.convert("RGBA")
                out_pil.putalpha(alpha_band.resize(out_pil.size, Image.LANCZOS))
            saved = _save_pil_image(out_pil, output_path, output_format=output_format)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": out_pil.width, "height": out_pil.height, "input_width": iw, "input_height": ih,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        vi = _probe_video_info(media_path)
        iw, ih = vi["width"], vi["height"]
        target_w = max(2, int(round(iw * out_scale)))
        target_h = max(2, int(round(ih * out_scale)))
        cap = cv2.VideoCapture(media_path)

        def _gen_sr_frames() -> Iterator[Any]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    sr_u8 = _tiled_sr_rgb(
                        rgb_u8, infer_tile_fn=_infer_tile_spandrel, native_scale=native_scale, tile_size=tile_size, tile_pad=tile_pad
                    )
                    if (sr_u8.shape[1], sr_u8.shape[0]) != (target_w, target_h):
                        sr_u8 = cv2.resize(sr_u8, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    yield sr_u8
            finally:
                cap.release()

        with _Heartbeat(f"upscaling video with {model_key}"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_sr_frames(), target_w, target_h, vi["fps"], output_path, crf=crf, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "input_width": iw, "input_height": ih,
            "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    # --- Swin2SR x4 (Native Transformers Swin2SRForImageSuperResolution) ---
    if backend == "swin2sr":
        from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor  # type: ignore

        repo_id = str(spec["repo_id"])
        tok = os.environ.get("HF_TOKEN") or None
        if cache_hit:
            s_model, s_proc = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kw = {"token": tok} if tok else {}
                s_proc = Swin2SRImageProcessor.from_pretrained(repo_id, **kw)
                s_model = Swin2SRForImageSuperResolution.from_pretrained(repo_id, **kw).to(device).eval()
                cache[cache_key] = (s_model, s_proc)

        native_scale = int(spec.get("native_scale", 4))
        out_scale = float(req_scale) if req_scale is not None else float(native_scale)
        # Keep Swin2SR tiles modest for window attention memory efficiency
        eff_tile = min(tile_size, 512)

        def _infer_tile_swin2sr(tile_rgb_u8: Any) -> Any:
            th, tw, _ = tile_rgb_u8.shape
            inputs = s_proc(Image.fromarray(tile_rgb_u8), return_tensors="pt").to(device)
            with torch.inference_mode():
                out = s_model(**inputs).reconstruction
            arr = out.squeeze(0).float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            arr = (arr * 255.0).round().astype(np.uint8)
            return arr[: th * native_scale, : tw * native_scale, :]

        meta = {"backend": "swin2sr", "repo_id": repo_id, "native_scale": native_scale, "scale": out_scale, "tile_size": eff_tile}
        if not is_video:
            pil_in = Image.open(media_path)
            iw, ih = pil_in.size
            has_alpha = pil_in.mode in {"RGBA", "LA"} or ("transparency" in pil_in.info)
            alpha_band = pil_in.convert("RGBA").split()[3] if has_alpha else None
            rgb_u8 = np.asarray(pil_in.convert("RGB"), dtype=np.uint8)
            with _Heartbeat(f"upscaling image with {model_key}"):
                sr_u8 = _tiled_sr_rgb(
                    rgb_u8, infer_tile_fn=_infer_tile_swin2sr, native_scale=native_scale, tile_size=eff_tile, tile_pad=tile_pad
                )
            out_pil = Image.fromarray(sr_u8, mode="RGB")
            target_w, target_h = max(1, int(round(iw * out_scale))), max(1, int(round(ih * out_scale)))
            if out_pil.size != (target_w, target_h):
                out_pil = out_pil.resize((target_w, target_h), Image.LANCZOS)
            if alpha_band is not None:
                out_pil = out_pil.convert("RGBA")
                out_pil.putalpha(alpha_band.resize(out_pil.size, Image.LANCZOS))
            saved = _save_pil_image(out_pil, output_path, output_format=output_format)
            return {
                "ok": True, "model": model_key, "output_path": saved,
                "width": out_pil.width, "height": out_pil.height, "input_width": iw, "input_height": ih,
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt, "metadata": meta,
            }

        vi = _probe_video_info(media_path)
        iw, ih = vi["width"], vi["height"]
        target_w = max(2, int(round(iw * out_scale)))
        target_h = max(2, int(round(ih * out_scale)))
        cap = cv2.VideoCapture(media_path)

        def _gen_swin_frames() -> Iterator[Any]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    sr_u8 = _tiled_sr_rgb(
                        rgb_u8, infer_tile_fn=_infer_tile_swin2sr, native_scale=native_scale, tile_size=eff_tile, tile_pad=tile_pad
                    )
                    if (sr_u8.shape[1], sr_u8.shape[0]) != (target_w, target_h):
                        sr_u8 = cv2.resize(sr_u8, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    yield sr_u8
            finally:
                cap.release()

        with _Heartbeat(f"upscaling video with {model_key}"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_swin_frames(), target_w, target_h, vi["fps"], output_path, crf=crf, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "input_width": iw, "input_height": ih,
            "frame_count": nframes, "fps": round(vi["fps"], 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": meta,
        }

    # --- RIFE v4.25 (AI Video Frame Interpolation preserving audio) ---
    if backend == "rife":
        if not is_video:
            raise ValueError("`rife-v4.25` requires a video file (.mp4/.mov/.mkv/.webm) as `media_path`.")
        import torch.nn.functional as F  # type: ignore

        weight_path = _remote_root(job) / "weights" / str(spec["weight_filename"])
        if not (weight_path.is_file() and weight_path.stat().st_size > 1024):
            try:
                _download_file(str(spec["weight_url"]), weight_path, label="downloading RIFE v4.25 weights")
            except Exception as dl_exc:
                print(f"[vision-worker] Primary RIFE download failed ({dl_exc}); trying HF fallback...", flush=True)
                from huggingface_hub import hf_hub_download  # type: ignore

                hf_p = hf_hub_download(
                    repo_id=str(spec["hf_fallback_repo"]),
                    filename=str(spec["hf_fallback_file"]),
                )
                weight_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hf_p, weight_path)

        rife_dtype = torch.float16 if device.type == "cuda" else torch.float32
        if cache_hit:
            flownet = cache[cache_key]
        else:
            with _Heartbeat("loading RIFE v4.25 IFNet"):
                flownet = _build_rife_v425_modules(weight_path, device, rife_dtype)
                cache[cache_key] = flownet

        vi = _probe_video_info(media_path)
        src_fps = float(vi["fps"] or 24.0)
        target_fps = params.get("target_fps")
        fps_mult = float(params.get("fps_multiplier") or 2.0)
        if target_fps is not None:
            out_fps = float(target_fps)
            eff_mult = out_fps / max(1e-3, src_fps)
        else:
            eff_mult = max(1.0, fps_mult)
            out_fps = src_fps * eff_mult

        w, h = int(vi["width"]), int(vi["height"])
        modulo = 64
        pw = math.ceil(w / modulo) * modulo
        ph = math.ceil(h / modulo) * modulo
        pad_box = (0, pw - w, 0, ph - h)

        ten_flow_div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float32, device=device)
        ten_h = torch.linspace(-1.0, 1.0, pw, dtype=torch.float32, device=device).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
        ten_v = torch.linspace(-1.0, 1.0, ph, dtype=torch.float32, device=device).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
        backwarp_grid = torch.cat([ten_h, ten_v], dim=1)

        def _frame_to_t(rgb_u8: Any) -> Any:
            t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=rife_dtype)
            t = t / 255.0
            if pad_box[1] or pad_box[3]:
                t = F.pad(t, pad_box)
            return t

        def _t_to_frame(ten: Any) -> Any:
            cropped = ten[0, :, :h, :w].float().clamp_(0.0, 1.0)
            return (cropped.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

        is_int_mult = abs(eff_mult - round(eff_mult)) < 1e-3 and round(eff_mult) >= 1
        int_mult = int(round(eff_mult)) if is_int_mult else 0
        sc_thresh = float((params.get("extra_params") or {}).get("scene_cut_threshold", 0.35))

        cap = cv2.VideoCapture(media_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for RIFE interpolation: {media_path}")

        def _gen_rife_frames() -> Iterator[Any]:
            try:
                ok, bgr0 = cap.read()
                if not ok:
                    return
                rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
                t0_img = _frame_to_t(rgb0)
                with torch.inference_mode():
                    f0 = flownet.encode(t0_img)

                if is_int_mult:
                    while True:
                        yield rgb0
                        ok, bgr1 = cap.read()
                        if not ok:
                            break
                        rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
                        t1_img = _frame_to_t(rgb1)
                        with torch.inference_mode():
                            f1 = flownet.encode(t1_img)
                            diff = float((t0_img - t1_img).abs().mean().item())
                            for step in range(1, int_mult):
                                if diff > sc_thresh:
                                    yield rgb0
                                else:
                                    ts = torch.full((1, 1, ph, pw), step / float(int_mult), dtype=rife_dtype, device=device)
                                    mid = flownet(t0_img, t1_img, ts, ten_flow_div, backwarp_grid, f0, f1)
                                    yield _t_to_frame(mid)
                        rgb0, t0_img, f0 = rgb1, t1_img, f1
                else:
                    # Arbitrary target_fps resampling using sliding pair buffer
                    src_idx = 0
                    out_idx = 0
                    ok1, bgr1 = cap.read()
                    if not ok1:
                        yield rgb0
                        return
                    rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
                    t1_img = _frame_to_t(rgb1)
                    with torch.inference_mode():
                        f1 = flownet.encode(t1_img)
                    while True:
                        src_pos = out_idx * src_fps / max(1e-3, out_fps)
                        while src_pos > src_idx + 1.0:
                            ok_next, bgr_next = cap.read()
                            if not ok_next:
                                yield rgb1
                                return
                            rgb0, t0_img, f0 = rgb1, t1_img, f1
                            rgb1 = cv2.cvtColor(bgr_next, cv2.COLOR_BGR2RGB)
                            t1_img = _frame_to_t(rgb1)
                            with torch.inference_mode():
                                f1 = flownet.encode(t1_img)
                            src_idx += 1
                        frac = max(0.0, min(1.0, src_pos - src_idx))
                        if frac < 1e-3:
                            yield rgb0
                        elif frac > 1.0 - 1e-3:
                            yield rgb1
                        else:
                            with torch.inference_mode():
                                diff = float((t0_img - t1_img).abs().mean().item())
                                if diff > sc_thresh:
                                    yield rgb0 if frac < 0.5 else rgb1
                                else:
                                    ts = torch.full((1, 1, ph, pw), frac, dtype=rife_dtype, device=device)
                                    mid = flownet(t0_img, t1_img, ts, ten_flow_div, backwarp_grid, f0, f1)
                                    yield _t_to_frame(mid)
                        out_idx += 1
            finally:
                cap.release()

        with _Heartbeat(f"interpolating video with RIFE v4.25 ({src_fps:.1f}fps -> {out_fps:.1f}fps)"):
            saved, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_rife_frames(), w, h, out_fps, output_path, crf=crf, audio_source=media_path
            )
        return {
            "ok": True, "model": model_key, "output_path": saved,
            "width": ew, "height": eh, "input_width": w, "input_height": h,
            "frame_count": nframes, "fps": round(out_fps, 3),
            "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {
                "backend": "rife",
                "source_fps": round(src_fps, 3),
                "output_fps": round(out_fps, 3),
                "fps_multiplier": round(eff_mult, 3),
            },
        }

    raise ValueError(f"Unsupported enhancement backend: {backend}")


# =============================================================================
# Modality 3: Talking-Head Lip-Sync (`lipsync`)
# =============================================================================
def _ensure_git_repo(git_url: str, dest: Path) -> Path:
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[vision-worker] Cloning {git_url} -> {dest}", flush=True)
    with _Heartbeat(f"cloning {dest.name}", interval_sec=15.0):
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", git_url, str(dest)],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"git clone failed for {git_url}:\n{proc.stderr[-1000:]}")
    return dest


def _patch_latentsync_decord_fallback(repo_dir: Path) -> None:
    """Allow LatentSync util.py to work cleanly even when `decord` has no wheel for newer Python."""
    if importlib.util.find_spec("decord") is not None:
        return
    util_py = repo_dir / "latentsync" / "utils" / "util.py"
    if not util_py.is_file():
        return
    text = util_py.read_text(encoding="utf-8")
    target = "from decord import AudioReader, VideoReader"
    if target not in text:
        return
    replacement = (
        "try:\n"
        "    from decord import AudioReader, VideoReader\n"
        "    _HAS_DECORD = True\n"
        "except ImportError:\n"
        "    AudioReader = VideoReader = None\n"
        "    _HAS_DECORD = False"
    )
    text = text.replace(target, replacement)
    text = text.replace("if use_decord:", "if use_decord and _HAS_DECORD:")
    text = text.replace(
        "def read_audio(audio_path: str, audio_sample_rate: int = 16000):",
        "def read_audio(audio_path: str, audio_sample_rate: int = 16000):\n"
        "    if not _HAS_DECORD:\n"
        "        import librosa\n"
        "        y, _ = librosa.load(audio_path, sr=audio_sample_rate, mono=True)\n"
        "        return torch.from_numpy(y).float()",
    )
    util_py.write_text(text, encoding="utf-8")


def _run_lipsync(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "latentsync-1.5")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    video_path = str(job["video_path"])
    audio_path = str(job["audio_path"])
    output_path = str(job["output_path"])
    seed = _set_seed(params.get("seed"))

    if spec["backend"] == "demo":
        saved, w, h, dur = _write_demo_mp4(output_path, video_path=video_path, audio_path=audio_path)
        return {
            "ok": True, "model": "demo", "output_path": saved,
            "width": w, "height": h, "duration_seconds": dur, "fps": 25.0,
            "cache_hit": True, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": {"backend": "demo", "seed": seed, "portrait_image_converted": not _is_video_file(video_path)},
        }

    _ensure_base_deps()
    backend = spec["backend"]
    _ensure_disk_headroom(min_free_gb=40.0)
    clear_model_cache()

    portrait_converted = False
    work_tmp = Path(tempfile.mkdtemp(prefix="vision_lipsync_"))
    try:
        effective_video = video_path
        if not _is_video_file(video_path):
            effective_video = _image_to_video_25fps(video_path, audio_path, str(work_tmp / "portrait_25fps.mp4"), fps=25)
            portrait_converted = True

        out_p = Path(output_path)
        if out_p.suffix.lower() != ".mp4":
            out_p = out_p.with_suffix(".mp4")
        out_p.parent.mkdir(parents=True, exist_ok=True)

        # --- ByteDance LatentSync 1.5 ---
        if backend == "latentsync":
            repo_dir = _ensure_git_repo(str(spec["git_url"]), _remote_root(job) / "repos" / "LatentSync")
            ckpt_dir = repo_dir / "checkpoints"

            needed_pkgs = [
                "diffusers>=0.32.0",
                "omegaconf>=2.3.0",
                "einops>=0.7.0",
                "opencv-python-headless>=4.9.0",
                "imageio>=2.31.0",
                "imageio-ffmpeg>=0.5.1",
                "ffmpeg-python>=0.2.0",
                "kornia>=0.7.0",
                "insightface>=0.7.3",
                "onnxruntime-gpu",
                "DeepCache>=0.1.1",
                "python_speech_features>=0.6",
                "face-alignment>=1.4.1",
                "scenedetect>=0.6.1",
                "soundfile>=0.12.1",
                "librosa>=0.10.2",
            ]
            missing = [
                p for p, mod in (
                    ("diffusers>=0.32.0", "diffusers"),
                    ("omegaconf>=2.3.0", "omegaconf"),
                    ("kornia>=0.7.0", "kornia"),
                    ("insightface>=0.7.3", "insightface"),
                    ("onnxruntime-gpu", "onnxruntime"),
                    ("DeepCache>=0.1.1", "DeepCache"),
                    ("python_speech_features>=0.6", "python_speech_features"),
                    ("face-alignment>=1.4.1", "face_alignment"),
                    ("scenedetect>=0.6.1", "scenedetect"),
                    ("imageio-ffmpeg>=0.5.1", "imageio_ffmpeg"),
                    ("ffmpeg-python>=0.2.0", "ffmpeg"),
                    ("soundfile>=0.12.1", "soundfile"),
                    ("librosa>=0.10.2", "librosa"),
                )
                if importlib.util.find_spec(mod) is None
            ]
            if missing:
                _pip_install(needed_pkgs, keep_core=True)
            if importlib.util.find_spec("decord") is None:
                if not _pip_install(["eva-decord"], keep_core=True, check=False):
                    _pip_install(["decord"], keep_core=True, check=False)
            _patch_latentsync_decord_fallback(repo_dir)

            unet_ckpt = ckpt_dir / "latentsync_unet.pt"
            whisper_ckpt = ckpt_dir / "whisper" / "tiny.pt"
            cache_hit = unet_ckpt.is_file() and whisper_ckpt.is_file()
            if not cache_hit:
                from huggingface_hub import snapshot_download  # type: ignore

                with _Heartbeat("downloading ByteDance/LatentSync-1.5 checkpoints"):
                    snapshot_download(
                        repo_id=str(spec["repo_id"]),
                        local_dir=str(ckpt_dir),
                        allow_patterns=[
                            "latentsync_unet.pt",
                            "stable_syncnet.pt",
                            "whisper/tiny.pt",
                            "auxiliary/*",
                            "config.json",
                        ],
                        token=os.environ.get("HF_TOKEN") or None,
                    )

            steps = int(params.get("steps") or 20)
            guidance = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 1.5)
            cmd = [
                sys.executable, "-m", "scripts.inference",
                "--unet_config_path", "configs/unet/stage2.yaml",
                "--inference_ckpt_path", str(unet_ckpt),
                "--inference_steps", str(steps),
                "--guidance_scale", str(guidance),
                "--seed", str(seed),
                "--enable_deepcache",
                "--video_path", effective_video,
                "--audio_path", audio_path,
                "--video_out_path", str(out_p),
                "--temp_dir", str(work_tmp / "ls_temp"),
            ]
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            with _Heartbeat("running LatentSync 1.5 inference"):
                proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_p.is_file():
                raise RuntimeError(
                    f"LatentSync 1.5 inference failed (rc={proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout)[-2000:]}"
                )

            vi = _probe_video_info(str(out_p))
            return {
                "ok": True, "model": model_key, "output_path": str(out_p),
                "width": vi.get("width"), "height": vi.get("height"),
                "duration_seconds": round(vi.get("duration") or 0.0, 3),
                "fps": round(vi.get("fps") or 25.0, 3),
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt,
                "metadata": {
                    "backend": "latentsync",
                    "steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "portrait_image_converted": portrait_converted,
                },
            }

        # --- TME Lyra Lab MuseTalk 1.5 ---
        if backend == "musetalk":
            repo_dir = _ensure_git_repo(str(spec["git_url"]), _remote_root(job) / "repos" / "MuseTalk")
            models_dir = repo_dir / "models"
            for sub in ("musetalkV15", "sd-vae", "whisper", "dwpose", "syncnet", "face-parse-bisent"):
                (models_dir / sub).mkdir(parents=True, exist_ok=True)

            mt_pkgs = [
                "diffusers>=0.30.2",
                "omegaconf>=2.3.0",
                "einops>=0.7.0",
                "opencv-python-headless>=4.9.0",
                "imageio[ffmpeg]>=2.31.0",
                "ffmpeg-python>=0.2.0",
                "soundfile>=0.12.1",
                "librosa>=0.10.2",
                "pyyaml>=6.0",
                "face-alignment>=1.4.1",
            ]
            if (
                importlib.util.find_spec("diffusers") is None
                or importlib.util.find_spec("omegaconf") is None
                or importlib.util.find_spec("face_alignment") is None
            ):
                _pip_install(mt_pkgs, keep_core=True)

            # Patch MuseTalk preprocessing.py with a pure face-alignment 68-point iBUG
            # landmark fallback whenever OpenMMLab `mmpose` is unavailable (e.g. Python 3.13 / CUDA 13).
            if importlib.util.find_spec("mmpose") is None:
                prep_py = repo_dir / "musetalk" / "utils" / "preprocessing.py"
                if prep_py.is_file():
                    prep_src = prep_py.read_text(encoding="utf-8", errors="ignore")
                    if "_USE_MMPOSE" not in prep_src:
                        prep_py.write_text(
                            """import sys
from os import listdir, path
import subprocess
import numpy as np
import cv2
import pickle
import os
import json
import torch
from tqdm import tqdm

_USE_MMPOSE = False
try:
    from mmpose.apis import inference_topdown, init_model
    from mmpose.structures import merge_data_samples
    from face_detection import FaceAlignment as _DetFA, LandmarksType as _DetLT
    _USE_MMPOSE = True
except Exception:
    _USE_MMPOSE = False

device = "cuda" if torch.cuda.is_available() else "cpu"
coord_placeholder = (0.0, 0.0, 0.0, 0.0)

if _USE_MMPOSE:
    config_file = './musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py'
    checkpoint_file = './models/dwpose/dw-ll_ucoco_384.pth'
    model = init_model(config_file, checkpoint_file, device=torch.device(device))
    fa = _DetFA(_DetLT._2D, flip_input=False, device=device)
else:
    import face_alignment
    _lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or getattr(face_alignment.LandmarksType, "_2D")
    _fa68 = face_alignment.FaceAlignment(_lt, flip_input=False, device=device)

def resize_landmark(landmark, w, h, new_w, new_h):
    landmark_norm = landmark / [w, h]
    return landmark_norm * [new_w, new_h]

def read_imgs(img_list):
    frames = []
    for img_path in tqdm(img_list):
        frames.append(cv2.imread(img_path))
    return frames

def _extract_68_and_bbox(frame_bgr):
    if _USE_MMPOSE:
        results = inference_topdown(model, frame_bgr)
        results = merge_data_samples(results)
        face_land_mark = results.pred_instances.keypoints[0][23:91].astype(np.int32)
        bbox = fa.get_detections_for_batch(np.asarray([frame_bgr]))
        return face_land_mark, (bbox[0] if bbox else None)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    preds = _fa68.get_landmarks_from_image(frame_rgb)
    if not preds:
        return None, None
    lm = np.asarray(preds[0], dtype=np.int32)
    return lm, (int(np.min(lm[:, 0])), int(np.min(lm[:, 1])), int(np.max(lm[:, 0])), int(np.max(lm[:, 1])))

def get_bbox_range(img_list, upperbondrange=0):
    frames = read_imgs(img_list)
    minus_vals, plus_vals = [], []
    for frame in tqdm(frames):
        lm, f = _extract_68_and_bbox(frame)
        if f is None or lm is None:
            continue
        minus_vals.append((lm[30] - lm[29])[1])
        plus_vals.append((lm[29] - lm[28])[1])
    if not minus_vals:
        return f"Total frame:「{len(frames)}」 no face detected"
    return f"Total frame:「{len(frames)}」 Manually adjust range : [ -{int(sum(minus_vals)/len(minus_vals))}~{int(sum(plus_vals)/len(plus_vals))} ] , the current value: {upperbondrange}"

def get_landmark_and_bbox(img_list, upperbondrange=0):
    frames = read_imgs(img_list)
    coords_list = []
    for frame in tqdm(frames):
        lm, f = _extract_68_and_bbox(frame)
        if f is None or lm is None:
            coords_list.append(coord_placeholder)
            continue
        half_face_coord = lm[29].copy()
        if upperbondrange != 0:
            half_face_coord[1] = upperbondrange + half_face_coord[1]
        half_face_dist = np.max(lm[:, 1]) - half_face_coord[1]
        upper_bond = max(0, int(half_face_coord[1] - half_face_dist))
        f_landmark = (int(np.min(lm[:, 0])), int(upper_bond), int(np.max(lm[:, 0])), int(np.max(lm[:, 1])))
        x1, y1, x2, y2 = f_landmark
        coords_list.append(f if (y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0) else f_landmark)
    return coords_list, frames
""",
                            encoding="utf-8",
                        )

            unet_path = models_dir / "musetalkV15" / "unet.pth"
            unet_cfg = models_dir / "musetalkV15" / "musetalk.json"
            fp_weights = models_dir / "face-parse-bisent" / "79999_iter.pth"
            res18_weights = models_dir / "face-parse-bisent" / "resnet18-5c106cde.pth"
            cache_hit = unet_path.is_file() and fp_weights.is_file() and (models_dir / "sd-vae" / "config.json").is_file()
            if not cache_hit:
                from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

                tok = os.environ.get("HF_TOKEN") or None
                with _Heartbeat("downloading MuseTalk 1.5 checkpoints"):
                    snapshot_download(
                        repo_id="TMElyralab/MuseTalk",
                        local_dir=str(models_dir),
                        allow_patterns=["musetalkV15/musetalk.json", "musetalkV15/unet.pth"],
                        token=tok,
                    )
                    snapshot_download(
                        repo_id="stabilityai/sd-vae-ft-mse",
                        local_dir=str(models_dir / "sd-vae"),
                        allow_patterns=["config.json", "diffusion_pytorch_model.bin", "diffusion_pytorch_model.safetensors"],
                        token=tok,
                    )
                    snapshot_download(
                        repo_id="openai/whisper-tiny",
                        local_dir=str(models_dir / "whisper"),
                        allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json"],
                        token=tok,
                    )
                    if importlib.util.find_spec("mmpose") is not None:
                        snapshot_download(
                            repo_id="yzd-v/DWPose",
                            local_dir=str(models_dir / "dwpose"),
                            allow_patterns=["dw-ll_ucoco_384.pth"],
                            token=tok,
                        )
                    snapshot_download(
                        repo_id="ByteDance/LatentSync",
                        local_dir=str(models_dir / "syncnet"),
                        allow_patterns=["latentsync_syncnet.pt"],
                        token=tok,
                    )
                    if not fp_weights.is_file():
                        try:
                            p = hf_hub_download("ManyOtherFunctions/face-parse-bisent", "79999_iter.pth")
                            shutil.copy2(p, fp_weights)
                        except Exception:
                            p = hf_hub_download("camenduru/MuseTalk", "face-parse-bisent/79999_iter.pth")
                            shutil.copy2(p, fp_weights)
                    if not res18_weights.is_file():
                        _download_file(
                            "https://download.pytorch.org/models/resnet18-5c106cde.pth",
                            res18_weights,
                            label="downloading resnet18 backbone",
                        )

            bbox_shift = int(params.get("bbox_shift") or 0)
            cfg_yaml = work_tmp / "musetalk_task.yaml"
            cfg_yaml.write_text(
                f"task_0:\n  video_path: {json.dumps(effective_video)}\n  audio_path: {json.dumps(audio_path)}\n  bbox_shift: {bbox_shift}\n",
                encoding="utf-8",
            )
            res_dir = work_tmp / "mt_out"
            res_dir.mkdir(parents=True, exist_ok=True)
            ffmpeg_bin = shutil.which("ffmpeg")
            ffmpeg_dir = os.path.dirname(ffmpeg_bin) if ffmpeg_bin else "/usr/bin"
            cmd = [
                sys.executable, "-m", "scripts.inference",
                "--inference_config", str(cfg_yaml),
                "--result_dir", str(res_dir),
                "--unet_model_path", str(unet_path),
                "--unet_config", str(unet_cfg),
                "--whisper_dir", str(models_dir / "whisper"),
                "--vae_type", "sd-vae",
                "--bbox_shift", str(bbox_shift),
                "--version", "v15",
                "--use_float16",
                "--output_vid_name", out_p.name,
                "--ffmpeg_path", ffmpeg_dir,
            ]
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            with _Heartbeat("running MuseTalk 1.5 inference"):
                proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, check=False)

            found_mp4s = list(res_dir.rglob("*.mp4"))
            if proc.returncode != 0 or not found_mp4s:
                raise RuntimeError(
                    f"MuseTalk 1.5 inference failed (rc={proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout)[-2000:]}"
                )
            found_mp4s.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            shutil.move(str(found_mp4s[0]), str(out_p))

            vi = _probe_video_info(str(out_p))
            return {
                "ok": True, "model": model_key, "output_path": str(out_p),
                "width": vi.get("width"), "height": vi.get("height"),
                "duration_seconds": round(vi.get("duration") or 0.0, 3),
                "fps": round(vi.get("fps") or 25.0, 3),
                "cache_hit": cache_hit, "elapsed_seconds": round(time.time() - t0, 3),
                "runtime": rt,
                "metadata": {
                    "backend": "musetalk",
                    "bbox_shift": bbox_shift,
                    "seed": seed,
                    "portrait_image_converted": portrait_converted,
                },
            }

        raise ValueError(f"Unsupported lip-sync backend: {backend}")
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def _materialize_remote_url(value: Optional[str], label: str, jid: str, default_ext: str = ".png") -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_VISION_REMOTE_ROOT") or "/content/colab_vision_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/flac": ".flac",
        "audio/ogg": ".ogg",
        "audio/mp4": ".m4a",
    }
    valid_exts = {
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff",
        ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
        ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
    }
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-vision-studio/1.0.2"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, default_ext)
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-vision-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


def _materialize_job_urls(job: Dict[str, Any]) -> Dict[str, Any]:
    jid = str(job.get("job_id") or "job")
    out = dict(job)
    for key, label, dext in (
        ("media_path", "media", ".png"),
        ("video_path", "video", ".mp4"),
        ("audio_path", "audio", ".wav"),
    ):
        if out.get(key):
            out[key] = _materialize_remote_url(str(out[key]), label, jid, default_ext=dext)
    return out


def _run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    action = str(job.get("action") or "probe").strip().lower()
    rt = probe_runtime()
    if action == "probe":
        return {"ok": True, "action": "probe", "runtime": rt}
    if action == "warmup":
        _ensure_base_deps()
        return {"ok": True, "action": "warmup", "model": job.get("model"), "runtime": probe_runtime()}
    job = _materialize_job_urls(job)
    if action == "segment":
        return _run_segment(job, rt)
    if action == "enhance":
        return _run_enhance(job, rt)
    if action == "lipsync":
        return _run_lipsync(job, rt)
    raise ValueError(f"Unsupported remote vision action: {action}")


def main_from_env() -> None:
    job_path = os.environ.get("COLAB_VISION_JOB_PATH")
    if not job_path or not os.path.isfile(job_path):
        raise RuntimeError(f"COLAB_VISION_JOB_PATH not found: {job_path}")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    result_path = job.get("result_path")
    try:
        res = _run_job(job)
    except Exception as exc:
        res = {
            "ok": False,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    print(f"{RESULT_SENTINEL}{json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main_from_env()
