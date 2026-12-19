"""Universal Zero-Dependency Stdio MCP Server for Colab Vision & Enhance Studio.

Unified single MCP service covering 3 open-source vision & post-production modalities on Google Colab GPUs:
- Cutout, Segmentation & Depth (`vision_segment`): BiRefNet, BiRefNet-Portrait, RMBG-1.4, Meta SAM 2.1 (Large / Base+ for images & video), Depth Anything V2 (Large / Small).
- Image & Video Enhancement (`vision_enhance`): Real-ESRGAN (x4 / x2 / anime via spandrel tiled inference), Swin2SR x4, RIFE v4.25 (AI video frame interpolation preserving audio).
- Talking-Head Lip-Sync (`vision_lipsync`): ByteDance LatentSync 1.5, TME MuseTalk 1.5 (supports portrait video or still image + audio).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO, Tuple

from . import __version__
from .client import ColabVisionClient, ColabVisionError
from .config import VisionStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import VISION_MODELS

SERVER_NAME = "colab-vision-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Vision & Enhance Studio runs mainstream open-source AI vision & post-production models on Google Colab GPUs across 3 unified modalities:\n"
    "- Cutout, Segmentation & Depth (`vision_segment`): `birefnet`, `birefnet-portrait`, `rmbg-1.4`, `sam2-hiera-large`, `sam2-hiera-base-plus` (points/box/auto on images & videos), `depth-anything-v2-large`, `depth-anything-v2-small`\n"
    "- Image & Video Enhancement (`vision_enhance`): `realesrgan-x4`, `realesrgan-x2`, `realesrgan-anime` (tiled spandrel SR on images & audio-preserving MP4), `swin2sr-x4`, `rife-v4.25` (2x/4x/60fps video frame interpolation)\n"
    "- Talking-Head Lip-Sync (`vision_lipsync`): `latentsync-1.5`, `musetalk-1.5` (accepts portrait MP4 video OR still portrait PNG/JPG + spoken audio)\n\n"
    "Workflow:\n"
    "1. Call `vision_list_models(task='all'|'segment'|'enhance'|'lipsync')` or `vision_doctor` to inspect models and Colab readiness.\n"
    "2. Call `vision_segment`, `vision_enhance`, or `vision_lipsync`. Long downloads/inference run detached in the background and return `job_id` within `wait_seconds`.\n"
    "3. If `status == 'running'`, poll `vision_job_status(job_id=..., wait_seconds=60)` until `status == 'completed'`.\n"
    "4. Always call `vision_stop_session` when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_ALL_MODELS = list(VISION_MODELS.keys())
_SEGMENT_MODELS = [k for k, v in VISION_MODELS.items() if v.task in {"segment", "all"}]
_ENHANCE_MODELS = [k for k, v in VISION_MODELS.items() if v.task in {"enhance", "all"}]
_LIPSYNC_MODELS = [k for k, v in VISION_MODELS.items() if v.task in {"lipsync", "all"}]


def _clamp_wait(raw: Any, default: float = 20.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "vision_list_models",
        "description": "List all built-in mainstream open-source Cutout/Segmentation/Depth, Enhancement/Frame-Interpolation, and Lip-Sync models with repo IDs, capabilities, license, and GPU recommendations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "enum": ["all", "segment", "enhance", "lipsync"],
                    "description": "Optional filter: all (default), segment, enhance, or lipsync.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "vision_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "vision_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "vision_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached vision models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "probe_remote": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "vision_start_session",
        "description": "Provision or reuse a persistent Colab GPU VM (with AUTO capacity fallback L4 -> A100 -> T4), sync worker, and optionally pre-install base vision dependencies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _ALL_MODELS},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_segment",
        "description": "Cutout, Promptable Segmentation & Depth Estimation: remove backgrounds (BiRefNet, BiRefNet-Portrait, RMBG-1.4), segment/track objects by points or bounding box on images & MP4 videos (Meta SAM 2.1), or estimate depth maps (Depth Anything V2).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_path": {"type": "string", "minLength": 1, "description": "Local path to input image (png/jpg/webp) or video (mp4/mov/mkv/webm)."},
                "model": {"type": "string", "enum": _SEGMENT_MODELS},
                "points": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "description": "SAM 2.1 prompt coordinates as [[x, y], ...] in pixel space.",
                },
                "point_labels": {
                    "type": "array",
                    "items": {"type": "integer", "enum": [0, 1]},
                    "description": "SAM 2.1 point labels (1 = foreground positive, 0 = background negative) matching `points`.",
                },
                "box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "SAM 2.1 bounding box [x1, y1, x2, y2] in pixel space.",
                },
                "return_mask": {"type": "boolean", "description": "Save binary/alpha matte mask instead of RGBA cutout."},
                "bg_color": {"type": "string", "description": "Background fill: 'transparent' (default for images), 'white', 'black', 'green', or '#RRGGBB'."},
                "colormap": {"type": "string", "enum": ["gray", "inferno", "turbo"], "description": "Depth map visualization colormap (for depth-anything-v2-*)."},
                "invert_mask": {"type": "boolean", "description": "Invert segmentation/cutout mask before compositing or saving."},
                "max_resolution": {"type": "integer", "minimum": 256, "maximum": 4096, "description": "Processing resolution for BiRefNet/RMBG (default 1024)."},
                "output_format": {"type": "string", "enum": ["png", "webp", "mp4"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["media_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_enhance",
        "description": "Image & Video Enhancement — Super-Resolution & AI Frame Interpolation: upscale photos or audio-preserving MP4 videos using Real-ESRGAN (x4/x2/anime via spandrel tiled GPU inference) or Swin2SR x4, or smoothly interpolate video frame rates (2x/4x/60fps) using RIFE v4.25.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_path": {"type": "string", "minLength": 1, "description": "Local path to input image or video (video required for rife-v4.25)."},
                "model": {"type": "string", "enum": _ENHANCE_MODELS},
                "scale": {"type": "number", "minimum": 1, "maximum": 8, "description": "Optional final resize scale multiplier (e.g., 2 or 4)."},
                "fps_multiplier": {"type": "number", "minimum": 1, "maximum": 8, "description": "Frame rate multiplier for RIFE v4.25 (e.g., 2 or 4; default 2)."},
                "target_fps": {"type": "number", "minimum": 1, "maximum": 240, "description": "Optional exact target FPS for RIFE v4.25 (overrides fps_multiplier, e.g., 60)."},
                "tile_size": {"type": "integer", "minimum": 256, "maximum": 1024, "description": "Tiled SR tile dimension in pixels (default 512)."},
                "tile_pad": {"type": "integer", "minimum": 0, "maximum": 128, "description": "Tiled SR overlap padding in pixels (default 32)."},
                "crf": {"type": "integer", "minimum": 0, "maximum": 51, "description": "H.264 video quality CRF (lower is higher quality, default 18)."},
                "output_format": {"type": "string", "enum": ["png", "jpg", "webp", "mp4"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["media_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_lipsync",
        "description": "Talking-Head Lip-Sync: synchronize a portrait video OR still portrait image (auto-converted to 25fps MP4) to spoken audio (.wav/.mp3) on Google Colab using ByteDance LatentSync 1.5 or TME MuseTalk 1.5.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "minLength": 1, "description": "Local path to portrait video (.mp4/.mov) OR still portrait image (.png/.jpg/.webp)."},
                "audio_path": {"type": "string", "minLength": 1, "description": "Local path to spoken audio track (.wav/.mp3/.m4a/.flac)."},
                "model": {"type": "string", "enum": _LIPSYNC_MODELS},
                "steps": {"type": "integer", "minimum": 5, "maximum": 100, "description": "Diffusion denoising steps for LatentSync 1.5 (default 20)."},
                "guidance_scale": {"type": "number", "minimum": 1.0, "maximum": 5.0, "description": "Classifier-free guidance scale for LatentSync 1.5 (default 1.5)."},
                "bbox_shift": {"type": "integer", "minimum": -100, "maximum": 100, "description": "Vertical face bounding box shift for MuseTalk 1.5 (default 0)."},
                "seed": {"type": "integer"},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["video_path", "audio_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_job_status",
        "description": "Poll a running background vision job (start_session / segment / enhance / lipsync) waiting up to wait_seconds, or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "vision_job_cancel",
        "description": "Cancel a running local background vision job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_restart_kernel",
        "description": "Restart the remote Colab Python kernel to clear VRAM and cached vision models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "vision_stop_session",
        "description": "Terminate one or all active Google Colab sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


def _extract_params(args: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: args[k] for k in keys if k in args and args[k] is not None}


class VisionMCPServer:
    def __init__(self, config: VisionStudioConfig) -> None:
        self.config = config
        self.client = ColabVisionClient(config)

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments or {}
        if name == "vision_list_models":
            return self.client.list_models(task=args.get("task"))
        if name == "vision_doctor":
            return self.client.doctor()
        if name == "vision_sessions":
            return self.client.list_sessions()
        if name == "vision_status":
            return self.client.status(
                session_name=args.get("session_name"),
                probe_remote=bool(args.get("probe_remote", False)),
            )
        if name == "vision_start_session":
            return start_background_job(
                self.config,
                action="start_session",
                kwargs={
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "high_mem": args.get("high_mem"),
                    "warmup": bool(args.get("warmup", False)),
                    "model": args.get("model"),
                    "force_recreate": bool(args.get("force_recreate", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "vision_segment":
            if not args.get("media_path"):
                raise ValueError("`media_path` is required for `vision_segment`.")
            params = _extract_params(
                args,
                (
                    "points",
                    "point_labels",
                    "box",
                    "return_mask",
                    "bg_color",
                    "colormap",
                    "invert_mask",
                    "max_resolution",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="segment",
                kwargs={
                    "media_path": str(args["media_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "vision_enhance":
            if not args.get("media_path"):
                raise ValueError("`media_path` is required for `vision_enhance`.")
            params = _extract_params(
                args,
                (
                    "scale",
                    "fps_multiplier",
                    "target_fps",
                    "tile_size",
                    "tile_pad",
                    "crf",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="enhance",
                kwargs={
                    "media_path": str(args["media_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "vision_lipsync":
            if not args.get("video_path"):
                raise ValueError("`video_path` is required for `vision_lipsync`.")
            if not args.get("audio_path"):
                raise ValueError("`audio_path` is required for `vision_lipsync`.")
            params = _extract_params(
                args,
                (
                    "steps",
                    "guidance_scale",
                    "bbox_shift",
                    "seed",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="lipsync",
                kwargs={
                    "video_path": str(args["video_path"]),
                    "audio_path": str(args["audio_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "vision_job_status":
            return get_job_status(
                self.config,
                job_id=args.get("job_id"),
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=0.0),
            )
        if name == "vision_job_cancel":
            if not args.get("job_id"):
                raise ValueError("`job_id` is required for `vision_job_cancel`.")
            return cancel_job(self.config, job_id=str(args["job_id"]))
        if name == "vision_restart_kernel":
            return self.client.restart_kernel(session_name=args.get("session_name"))
        if name == "vision_stop_session":
            return self.client.stop_session(
                session_name=args.get("session_name"),
                stop_all=bool(args.get("stop_all", False)),
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            pv = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                is_err = payload.get("ok") is False
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": is_err,
                    },
                }
            except (ColabVisionError, ValueError, FileNotFoundError) as exc:
                err_obj: Dict[str, Any] = {"ok": False, "error": str(exc)}
                if isinstance(exc, ColabVisionError) and exc.remote_traceback:
                    err_obj["remote_traceback"] = exc.remote_traceback
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                err_obj = {
                    "ok": False,
                    "error": f"{exc.__class__.__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Vision & Enhance Studio stdio MCP server")
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return VisionMCPServer(cfg).serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
