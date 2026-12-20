"""Unit and fake-colab integration tests for Colab Vision & Enhance Studio MCP."""

from __future__ import annotations

import json
import os
import stat
import struct
import sys
import tempfile
import unittest
import wave
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colab_vision_studio import __version__  # noqa: E402
from colab_vision_studio.config import VisionStudioConfig, parse_gpu_ladder  # noqa: E402
from colab_vision_studio.mcp_server import TOOL_DEFINITIONS, VisionMCPServer  # noqa: E402
from colab_vision_studio.models import VISION_MODELS, list_models_payload, normalize_vision_model  # noqa: E402


FAKE_COLAB_SCRIPT = r"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_COLAB_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
SESS_FILE = STATE / "sessions.json"
LOG_FILE = STATE / "commands.log"
REMOTE = STATE / "remote"
REMOTE.mkdir(parents=True, exist_ok=True)

def load_s():
    return json.loads(SESS_FILE.read_text()) if SESS_FILE.is_file() else {}

def save_s(d):
    SESS_FILE.write_text(json.dumps(d))

def map_r(p):
    if str(p).startswith(str(REMOTE)):
        return Path(p)
    return REMOTE / p.lstrip("/")

args = sys.argv[1:]
while args and args[0] in ("--auth", "--config"):
    args = args[2:]

cmd = args[0] if args else ""
rest = args[1:]
with LOG_FILE.open("a", encoding="utf-8") as fh:
    fh.write(f"{cmd} {' '.join(rest)}\n")

if cmd == "version":
    print("google-colab-cli 0.8.0-fake")
    sys.exit(0)
if cmd == "usage":
    print("Compute Units Balance: 99.50")
    sys.exit(0)
if cmd == "sessions":
    print(json.dumps(load_s()))
    sys.exit(0)
if cmd == "status":
    name = rest[rest.index("-s") + 1]
    s = load_s()
    if name in s:
        print(f"Session {name} running ({s[name]})")
        sys.exit(0)
    print(f"Session not found: {name}", file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    name = rest[rest.index("-s") + 1]
    gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else "CPU"
    if gpu == "L4" and os.environ.get("FAKE_503_L4") == "1":
        print("HTTP 503 Service Unavailable: no backend capacity for L4", file=sys.stderr)
        sys.exit(1)
    s = load_s()
    s[name] = gpu
    save_s(s)
    print(f"Created {name} ({gpu})")
    sys.exit(0)
if cmd == "upload":
    src, dst = rest[-2], rest[-1]
    target = map_r(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    print(f"Uploaded {src} -> {dst}")
    sys.exit(0)
if cmd == "download":
    src, dst = rest[-2], rest[-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(map_r(src), dst)
    print(f"Downloaded {src} -> {dst}")
    sys.exit(0)
if cmd == "exec":
    env = dict(os.environ)
    i = 0
    while i < len(rest):
        if rest[i] == "--env" and i + 1 < len(rest):
            k, v = rest[i + 1].split("=", 1)
            if k in ("COLAB_VISION_REMOTE_ROOT", "COLAB_VISION_JOB_PATH"):
                v = str(map_r(v))
            env[k] = v
            i += 2
        else:
            i += 1
    code = sys.stdin.read()
    jp = env.get("COLAB_VISION_JOB_PATH")
    if jp and os.path.isfile(jp):
        job = json.loads(Path(jp).read_text())
        for k in ("media_path", "video_path", "audio_path", "output_path", "result_path", "remote_root"):
            if job.get(k) and str(job[k]).startswith("/content/"):
                job[k] = str(map_r(str(job[k])))
        Path(jp).write_text(json.dumps(job))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)
if cmd == "restart-kernel":
    print("Restarted kernel")
    sys.exit(0)
if cmd == "stop":
    if "--all" in rest:
        save_s({})
    else:
        name = rest[rest.index("-s") + 1]
        s = load_s()
        s.pop(name, None)
        save_s(s)
    print("Stopped")
    sys.exit(0)
print(f"Unknown cmd: {cmd}", file=sys.stderr)
sys.exit(2)
"""


def _make_dummy_png(path: Path, width: int = 32, height: int = 32) -> Path:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend(((x * 7) % 256, (y * 7) % 256, 128, 255))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows)))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return path


def _make_dummy_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    return path


class VisionStudioUnitTests(unittest.TestCase):
    def test_models_and_aliases(self) -> None:
        self.assertGreaterEqual(len(VISION_MODELS), 15)
        self.assertTrue(all(not spec.gated for spec in VISION_MODELS.values()))
        self.assertEqual(normalize_vision_model("biref", expected_task="segment"), "birefnet")
        self.assertEqual(normalize_vision_model("rmbg", expected_task="segment"), "rmbg-1.4")
        self.assertEqual(normalize_vision_model("sam2", expected_task="segment"), "sam2-hiera-large")
        self.assertEqual(normalize_vision_model("depth", expected_task="segment"), "depth-anything-v2-large")
        self.assertEqual(normalize_vision_model("esrgan", expected_task="enhance"), "realesrgan-x4")
        self.assertEqual(normalize_vision_model("rife", expected_task="enhance"), "rife-v4.25")
        self.assertEqual(normalize_vision_model("latentsync", expected_task="lipsync"), "latentsync-1.5")
        self.assertEqual(normalize_vision_model("musetalk", expected_task="lipsync"), "musetalk-1.5")
        with self.assertRaises(ValueError):
            normalize_vision_model("realesrgan-x4", expected_task="segment")
        with self.assertRaises(ValueError):
            normalize_vision_model("birefnet", expected_task="lipsync")

    def test_task_filter(self) -> None:
        seg = list_models_payload("segment")
        enh = list_models_payload("enhance")
        lip = list_models_payload("lipsync")
        self.assertTrue(all(m["task"] in {"segment", "all"} for m in seg))
        self.assertTrue(all(m["task"] in {"enhance", "all"} for m in enh))
        self.assertTrue(all(m["task"] in {"lipsync", "all"} for m in lip))
        self.assertIn("birefnet", {m["key"] for m in seg})
        self.assertIn("rife-v4.25", {m["key"] for m in enh})
        self.assertIn("latentsync-1.5", {m["key"] for m in lip})

    def test_gpu_ladder(self) -> None:
        self.assertEqual(parse_gpu_ladder("L4:hm,T4"), (("L4", True), ("T4", False)))

    def test_manifest_matches_mcp_tools_and_constraints(self) -> None:
        manifest = json.loads((ROOT / "manifest.avemo.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schemaVersion"], "1")
        self.assertEqual(manifest["slug"], "colab-vision-studio")
        self.assertEqual(manifest["version"], __version__)
        self.assertLessEqual(len(manifest["summary"]), 240)
        self.assertLessEqual(len(manifest["tags"]), 10)

        m_actions = {a["name"]: a for a in manifest["actions"]}
        t_defs = {t["name"]: t for t in TOOL_DEFINITIONS}
        self.assertEqual(list(m_actions.keys()), list(t_defs.keys()))
        self.assertEqual(len(t_defs), 12)

        for name, m_act in m_actions.items():
            t_def = t_defs[name]
            self.assertIs(m_act["inputSchema"].get("additionalProperties"), False, name)
            self.assertIs(t_def["inputSchema"].get("additionalProperties"), False, name)
            self.assertEqual(
                set(m_act["inputSchema"].get("properties", {}).keys()),
                set(t_def["inputSchema"].get("properties", {}).keys()),
                f"Property mismatch on {name}",
            )
            self.assertEqual(
                m_act["inputSchema"].get("required", []),
                t_def["inputSchema"].get("required", []),
                f"Required mismatch on {name}",
            )

    def test_remote_worker_is_self_contained(self) -> None:
        src = (ROOT / "src" / "colab_vision_studio" / "remote_worker.py").read_text(encoding="utf-8")
        self.assertNotIn("from colab_vision_studio", src)
        self.assertNotIn("import colab_vision_studio", src)
        self.assertNotIn("from .", src)


class VisionStudioIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.fake_bin = self.base / "colab"
        self.fake_bin.write_text(FAKE_COLAB_SCRIPT, encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.state = self.base / "fake_state"
        os.environ["FAKE_COLAB_STATE"] = str(self.state)
        os.environ["FAKE_503_L4"] = "1"
        self.cfg = VisionStudioConfig(
            colab_bin=str(self.fake_bin),
            session_name="vision-test",
            gpu="AUTO",
            output_dir=self.base / "outputs",
            state_dir=self.base / "state",
        ).validate()
        self.server = VisionMCPServer(self.cfg)

    def tearDown(self) -> None:
        os.environ.pop("FAKE_COLAB_STATE", None)
        os.environ.pop("FAKE_503_L4", None)
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict) -> dict:
        resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert resp is not None
        return json.loads(resp["result"]["content"][0]["text"])

    def test_all_12_tools_demo_roundtrip_and_503_fallback(self) -> None:
        # 1. vision_list_models & vision_doctor & vision_sessions
        models = self._call("vision_list_models", {"task": "all"})
        self.assertTrue(models["ok"])
        self.assertGreaterEqual(len(models["models"]), 15)

        doc = self._call("vision_doctor", {})
        self.assertTrue(doc["ok"], doc)

        sess = self._call("vision_sessions", {})
        self.assertTrue(sess["ok"])

        # 2. vision_start_session (tests L4 HTTP 503 fallback -> A100)
        st = self._call("vision_start_session", {"gpu": "AUTO", "wait_seconds": 30})
        self.assertTrue(st["ok"], st)
        self.assertEqual(st["gpu"], "A100")

        # 3. vision_status with remote probe
        status = self._call("vision_status", {"probe_remote": True})
        self.assertTrue(status["ok"], status)
        self.assertTrue(status["active"])
        self.assertIn("remote_probe", status)
        self.assertTrue(status["remote_probe"]["ok"])

        # Prepare local dummy image & audio
        in_png = _make_dummy_png(self.base / "portrait.png", 32, 32)
        in_wav = _make_dummy_wav(self.base / "speech.wav")

        # 4. vision_segment demo -> RGBA PNG cutout
        seg = self._call(
            "vision_segment",
            {"media_path": str(in_png), "model": "demo", "bg_color": "transparent", "wait_seconds": 30},
        )
        self.assertTrue(seg["ok"], seg)
        seg_out = Path(seg["output_path"])
        self.assertTrue(seg_out.is_file())
        self.assertEqual(seg_out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

        # 5. vision_enhance demo -> 2x upscaled PNG
        enh = self._call(
            "vision_enhance",
            {"media_path": str(in_png), "model": "demo", "scale": 2, "wait_seconds": 30},
        )
        self.assertTrue(enh["ok"], enh)
        enh_out = Path(enh["output_path"])
        self.assertTrue(enh_out.is_file())
        self.assertEqual(enh["width"], 64)
        self.assertEqual(enh["height"], 64)

        # 6. vision_lipsync demo -> portrait image + wav -> MP4
        lip = self._call(
            "vision_lipsync",
            {"video_path": str(in_png), "audio_path": str(in_wav), "model": "demo", "wait_seconds": 30},
        )
        self.assertTrue(lip["ok"], lip)
        lip_out = Path(lip["output_path"])
        self.assertTrue(lip_out.is_file())
        self.assertEqual(lip_out.suffix, ".mp4")
        self.assertGreater(lip["file_size_bytes"], 100)

        # 7. vision_job_status & vision_job_cancel
        jobs = self._call("vision_job_status", {})
        self.assertTrue(jobs["ok"])
        self.assertGreaterEqual(len(jobs["jobs"]), 4)
        one_job = self._call("vision_job_status", {"job_id": seg["job_id"]})
        self.assertEqual(one_job["status"], "completed")

        cancel_missing = self._call("vision_job_cancel", {"job_id": "nonexistent_job"})
        self.assertFalse(cancel_missing["ok"])

        # 8. vision_restart_kernel (must invoke `restart-kernel`, NOT `restart`)
        rk = self._call("vision_restart_kernel", {})
        self.assertTrue(rk["ok"], rk)
        cmds_log = (self.state / "commands.log").read_text(encoding="utf-8")
        self.assertIn("restart-kernel -s vision-test", cmds_log)

        # 9. vision_stop_session
        stopped = self._call("vision_stop_session", {"stop_all": True})
        self.assertTrue(stopped["ok"], stopped)


if __name__ == "__main__":
    unittest.main()
