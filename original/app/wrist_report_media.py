"""Spool annotated wrist frames and multiplex a self-contained offline replay."""
import base64
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock

import cv2
import numpy as np


JSON_TOKEN = "__WRIST_REPORT_JSON__"
VIDEO_TOKEN = "__WRIST_VIDEO_BASE64__"
# One input JPEG tick at FFmpeg's default 25 fps represents one millisecond of camera time.
JPEG_TICK_MS = 40


class MediaBundle:
    def __init__(self, output: Path, template: Path):
        self.output = Path(output).resolve()
        self.template = Path(template).read_text(encoding="utf-8")
        if any(self.template.count(t) != 1 for t in (JSON_TOKEN, VIDEO_TOKEN)):
            raise ValueError("回放模板缺少唯一的视频或数据插入位置")
        if self.output.exists():
            raise FileExistsError(f"报告已存在，请更换输出文件名：{self.output}")
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg is None:
            raise RuntimeError("需要包含 libx264 的 ffmpeg；在 Jetson 安装 ffmpeg 后重新运行")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.scratch = Path(tempfile.mkdtemp(dir=self.output.parent, prefix=".wrist-record-"))
        self._keep = False
        self._size = None
        self._lock = Lock()
        self._records = {}
        self._serial = 0
        self._fps_option = "-fps_mode"
        try:
            # Exercise JPEG demux, variable timestamps, H.264 encoder and MP4 muxer before motion.
            self._write_jpeg("probe.jpg", np.zeros((16, 16, 3), np.uint8))
            self._manifest([(0, "probe.jpg")], 20)
            try:
                self._encode()
            except RuntimeError as exc:
                if "fps_mode" not in str(exc):
                    raise
                self._fps_option = "-vsync"  # FFmpeg 4.x as shipped with Ubuntu 22.04.
                self._encode()
            self._publish(self.scratch / "clip.mp4", self.scratch / "publish-test")
            for name in ("probe.jpg", "clip.mp4", "publish-test", "frames.ffconcat"):
                (self.scratch / name).unlink(missing_ok=True)
        except BaseException:
            self.close()
            raise

    def _write_jpeg(self, filename, bgr):
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise OSError("腕图 JPEG 编码失败")
        (self.scratch / filename).write_bytes(encoded)

    @staticmethod
    def _pixel(uv):
        if uv is None:
            return None
        xy = np.asarray(uv, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("图像标记必须是有限的 (u,v) 像素或空值")
        return xy.tolist()

    def add_frame(self, t, bgr, red, green, *, keyframe=False):
        if not math.isfinite(t) or t < 0:
            raise ValueError("图像时间必须是非负的有限秒数")
        # Floor PTS so seeking to the original exposure time selects this image.
        ms = math.floor(1000 * t + 1e-9)
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("录像帧须为 uint8 BGR 三通道图像")
        h, w = bgr.shape[:2]
        if min(h, w) < 1:
            raise ValueError("录像帧尺寸无效")
        red, green = self._pixel(red), self._pixel(green)
        with self._lock:
            if self._size is not None and self._size != (w, h):
                raise ValueError("录制期间腕图分辨率改变")
            self._size = w, h
            old = self._records.get(ms)
            if old is not None and (old[0] or not keyframe):
                return
            self._serial += 1
            name = f"img{self._serial:09d}.jpg"
        # JPEG compression and disk I/O can overlap across the video and control threads.
        view = bgr.copy()
        if red is not None:
            cv2.circle(view, tuple(np.rint(red).astype(int)), 8, (0, 0, 255), 2, cv2.LINE_AA)
        if green is not None:
            cv2.drawMarker(view, tuple(np.rint(green).astype(int)), (0, 255, 0),
                           cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        self._write_jpeg(name, view)
        with self._lock:
            old = self._records.get(ms)
            if old is not None and (old[0] or not keyframe):
                (self.scratch / name).unlink()
                return
            self._records[ms] = (keyframe, name, {"t": ms / 1000, "red": red, "green": green})
            if old is not None:
                (self.scratch / old[1]).unlink()

    @property
    def frames(self):
        with self._lock:
            return [v[2] for _, v in sorted(self._records.items())]

    def _manifest(self, timeline, end_ms):
        # Older concat parsers accept file/duration but reject per-file options.
        # Stretch the input intervals onto whole JPEG ticks; _encode restores real time.
        lines = ["ffconcat version 1.0"]
        for i, (ms, name) in enumerate(timeline):
            next_ms = timeline[i + 1][0] if i + 1 < len(timeline) else end_ms
            duration_s = (next_ms - ms) * JPEG_TICK_MS / 1000
            lines.extend((f"file {name}", f"duration {duration_s:.3f}"))
        # concat needs a trailing image for the last duration to take effect.
        lines.append(f"file {timeline[-1][1]}")
        (self.scratch / "frames.ffconcat").write_text("\n".join(lines) + "\n", encoding="ascii")

    def _encode(self):
        args = [self.ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-copyts",
                "-f", "concat", "-safe", "0", "-i", "frames.ffconcat", "-an",
                "-vf", f"settb=1/1000,setpts=PTS/{JPEG_TICK_MS},pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "20",
                "-x264-params", "fps=30/1:force-cfr=0", "-force_key_frames", "expr:gte(t,n_forced*2)",
                "-bf", "0", self._fps_option, "vfr", "-enc_time_base", "1:1000",
                "-video_track_timescale", "1000", "-movflags", "+faststart", "clip.mp4"]
        result = subprocess.run(args, cwd=self.scratch, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[-2500:]
            raise RuntimeError(f"ffmpeg 编码失败：{detail}")

    def _embed(self, metadata, has_video):
        body = self.template
        # A script element is parsed as raw HTML text even when its type is application/json.
        report_json = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        report_json = report_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        result_path = self.scratch / "report.html"
        with result_path.open("wb") as out:
            for token in sorted((VIDEO_TOKEN, JSON_TOKEN), key=self.template.index):
                before, body = body.split(token, 1)
                out.write(before.encode("utf-8"))
                if token == JSON_TOKEN:
                    out.write(report_json.encode("utf-8"))
                elif has_video:
                    with (self.scratch / "clip.mp4").open("rb") as clip:
                        while chunk := clip.read(3 * 256 * 1024):
                            out.write(base64.b64encode(chunk))
            out.write(body.encode("utf-8"))
        self._publish(result_path, self.output)

    @staticmethod
    def _publish(source, target):
        # Both operations fail if a concurrent run already published the chosen name.
        if os.name == "nt":
            os.rename(source, target)
        else:
            os.link(source, target)

    def finish(self, payload):
        """Finalize after camera capture stops. Preserve recovery files on packaging failure."""
        frames = self.frames
        width, height = self._size or (0, 0)
        try:
            duration = float(payload["duration_s"])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("录制时长须为非负有限值")
            metadata = dict(payload, frames=frames, has_video=bool(frames), width=width, height=height)
            if frames:
                timeline = [(ms, value[1]) for ms, value in sorted(self._records.items())]
                end_ms = max(timeline[-1][0] + 1, math.ceil(1000 * duration))
                metadata["duration_s"] = end_ms / 1000
                if timeline[0][0] > 0:
                    self._write_jpeg("leading.jpg", np.zeros((height, width, 3), np.uint8))
                    timeline.insert(0, (0, "leading.jpg"))
                self._manifest(timeline, end_ms)
            (self.scratch / "report.json").write_text(
                json.dumps(metadata, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            if frames:
                self._encode()
            self._embed(metadata, bool(frames))
        except BaseException as exc:
            self._keep = True
            raise RuntimeError(f"报告未保存，保留录制文件供恢复：{self.scratch}；原因：{exc}") from exc
        self.close()
        return self.output

    def close(self):
        if not self._keep and self.scratch.exists():
            shutil.rmtree(self.scratch)
