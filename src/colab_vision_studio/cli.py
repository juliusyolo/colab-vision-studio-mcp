"""CLI entrypoint for Colab Vision & Enhance Studio."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .client import ColabVisionClient
from .config import load_config


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab-vision-studio",
        description="Run open-source Cutout, Segmentation, Depth, Super-Resolution, Frame Interpolation & Lip-Sync models on Google Colab GPUs",
    )
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models")
    p_models.add_argument("--task", default="all", choices=["all", "segment", "enhance", "lipsync"])
    sub.add_parser("doctor")
    sub.add_parser("sessions")

    p_seg = sub.add_parser("segment")
    p_seg.add_argument("media_path")
    p_seg.add_argument("--model", default=None)
    p_seg.add_argument("--bg-color", default=None)
    p_seg.add_argument("--colormap", default=None, choices=["gray", "inferno", "turbo"])
    p_seg.add_argument("--return-mask", action="store_true")
    p_seg.add_argument("--invert-mask", action="store_true")
    p_seg.add_argument("--output-format", default=None)
    p_seg.add_argument("--output-dir", default=None)

    p_enh = sub.add_parser("enhance")
    p_enh.add_argument("media_path")
    p_enh.add_argument("--model", default=None)
    p_enh.add_argument("--scale", type=float, default=None)
    p_enh.add_argument("--fps-multiplier", type=float, default=None)
    p_enh.add_argument("--target-fps", type=float, default=None)
    p_enh.add_argument("--tile-size", type=int, default=None)
    p_enh.add_argument("--output-format", default=None)
    p_enh.add_argument("--output-dir", default=None)

    p_lip = sub.add_parser("lipsync")
    p_lip.add_argument("video_path")
    p_lip.add_argument("audio_path")
    p_lip.add_argument("--model", default=None)
    p_lip.add_argument("--steps", type=int, default=None)
    p_lip.add_argument("--guidance-scale", type=float, default=None)
    p_lip.add_argument("--bbox-shift", type=int, default=None)
    p_lip.add_argument("--output-dir", default=None)

    p_restart = sub.add_parser("restart-kernel")
    p_restart.add_argument("--session", default=None)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--all", action="store_true")
    p_stop.add_argument("--session", default=None)

    args = parser.parse_args(argv)
    client = ColabVisionClient(load_config(args.config))

    if args.cmd == "models":
        res = client.list_models(task=args.task)
    elif args.cmd == "doctor":
        res = client.doctor()
    elif args.cmd == "sessions":
        res = client.list_sessions()
    elif args.cmd == "segment":
        params: Dict[str, Any] = {
            "bg_color": args.bg_color,
            "colormap": args.colormap,
            "return_mask": args.return_mask,
            "invert_mask": args.invert_mask,
            "output_format": args.output_format,
        }
        res = client.segment(
            media_path=args.media_path,
            model=args.model,
            output_dir=args.output_dir,
            params={k: v for k, v in params.items() if v is not None},
        )
    elif args.cmd == "enhance":
        params = {
            "scale": args.scale,
            "fps_multiplier": args.fps_multiplier,
            "target_fps": args.target_fps,
            "tile_size": args.tile_size,
            "output_format": args.output_format,
        }
        res = client.enhance(
            media_path=args.media_path,
            model=args.model,
            output_dir=args.output_dir,
            params={k: v for k, v in params.items() if v is not None},
        )
    elif args.cmd == "lipsync":
        params = {
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "bbox_shift": args.bbox_shift,
        }
        res = client.lipsync(
            video_path=args.video_path,
            audio_path=args.audio_path,
            model=args.model,
            output_dir=args.output_dir,
            params={k: v for k, v in params.items() if v is not None},
        )
    elif args.cmd == "restart-kernel":
        res = client.restart_kernel(session_name=args.session)
    elif args.cmd == "stop":
        res = client.stop_session(session_name=args.session, stop_all=args.all)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
