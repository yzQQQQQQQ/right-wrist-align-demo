#!/usr/bin/env python3
"""记录右腕微调过程，生成带视频、轨迹和逐步数据的单文件 HTML。"""
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

from wrist_auto import align_wrist, auto_parser, auto_setup
from wrist_report_capture import Capture
from wrist_report_media import MediaBundle
from wrist_step import wrist_session


class Timeline:
    """Motion events and exposure stamps share the control node's ROS clock."""

    def __init__(self, capture, now_s, payload):
        self.capture = capture
        self.now_s = now_s
        self.payload = payload
        self.steps = 0

    def observation(self, frame, green, error, delta):
        self.capture.check()
        t = self.capture.keyframe(frame, green)
        stamp = frame.header.stamp
        camera = frame.camera
        if "camera_model" not in self.payload["config"]:
            self.payload["config"]["camera_model"] = {
                "width": camera.width, "height": camera.height, "domain": camera.domain,
                "K": camera.k.tolist(), "D": camera.d.tolist(), "R": camera.rect.tolist(),
                "distortion_model": camera.model,
            }
        distance = float(np.linalg.norm(frame.uv - green))
        self.payload["events"].append({
            "t": round(t * 1000) / 1000, "kind": "observation", "step": self.steps,
            "image_stamp_ns": str(stamp.sec * 1_000_000_000 + stamp.nanosec),
            "red": frame.uv.tolist(), "green": green.tolist(),
            "error_px": distance, "error_mm": (1000 * error).tolist(),
            "proposed_delta_mm": ((1000 * delta).tolist() if distance > self.payload["config"]["tol_px"]
                                  else [0.0, 0.0, 0.0]),
        })

    def motion(self, kind, step, delta, message=""):
        self.payload["events"].append({
            "t": self.now_s(), "kind": kind, "step": step,
            "delta_mm": (1000 * delta).tolist(), "message": message,
        })

    def move_start(self, delta):
        self.capture.check()
        self.motion("move_start", self.steps + 1, delta)

    def move_done(self, delta):
        self.steps += 1
        self.motion("move_done", self.steps, delta)

    def move_error(self, delta, exc):
        self.motion("move_error", self.steps + 1, delta, str(exc) or type(exc).__name__)


def record_run(args, setup, media, payload):
    with wrist_session("right_wrist_record_align", args.execute, setup.camera) as (node, sdk, latest):
        clock = node.get_clock()
        origin_ns = clock.now().nanoseconds
        payload["config"]["ros_origin_ns"] = str(origin_ns)

        def now_s():
            return max(0.0, (clock.now().nanoseconds - origin_ns) / 1e9)

        capture = Capture(setup, args.roi_frac, args.fps, origin_ns, media)
        timeline = Timeline(capture, now_s, payload)
        try:
            capture.start()
            capture.wait_ready()
            align_wrist(node, sdk, latest, setup, args.roi_frac, args.tol_px, recorder=timeline)
        finally:
            try:
                capture.stop()
            finally:
                payload["stats"] = capture.stats
                payload["poses"] = capture.poses
                payload["duration_s"] = now_s()
        capture.check()


def main():
    parser = auto_parser(__doc__)
    parser.add_argument("--output", type=Path, help="新 HTML 路径（默认 reports/wrist_日期_时间.html）")
    parser.add_argument("--fps", type=int, default=10, help="连续腕图的采样帧率上限，默认 10；控制用帧另外保留")
    args = parser.parse_args()
    if not 1 <= args.fps <= 60:
        parser.error("--fps 取 1 到 60 的整数")
    setup = auto_setup(parser, args)
    started = datetime.now().astimezone()
    output = args.output or Path("reports") / started.strftime("wrist_%Y%m%d_%H%M%S_%f.html")
    if output.suffix.lower() != ".html":
        parser.error("--output 需要 .html 扩展名")
    payload = {
        "started": started.isoformat(timespec="seconds"), "status": "采集中", "reason": "",
        "duration_s": 0.0, "events": [], "stats": {}, "poses": [],
        "config": {
            "mode": "执行" if args.execute else "预览", "fps": args.fps,
            "rgb_topic": setup.camera["rgb"], "optical_frame": setup.camera["optical_frame"],
            "gap_mm": 1000 * setup.gap_m, "step_mm": 1000 * setup.step_m, "tol_px": args.tol_px,
            "roi_frac": args.roi_frac, "configured_roi_px": setup.camera.get("roi"),
            "tool_axis": setup.axis.tolist(), "tcp_mm": (1000 * setup.tcp).tolist(),
            "handeye_file": args.report.name, "T_wrist_from_camera_m": setup.handeye.tolist(),
        },
    }
    media = MediaBundle(output, Path(__file__).with_name("wrist_replay.html"))
    try:
        try:
            record_run(args, setup, media, payload)
            payload["status"] = "已对齐" if args.execute else "预览"
        except BaseException as exc:
            payload["status"] = "已中断" if isinstance(exc, KeyboardInterrupt) else "异常结束"
            payload["reason"] = str(exc) or type(exc).__name__
            raise
        finally:
            payload["events"].sort(key=lambda item: item["t"])
            print("正在将视频和记录写入 HTML…", flush=True)
            media.finish(payload)
            print(f"回放文件：{output.resolve()}", flush=True)
    finally:
        media.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断连续微调。")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"录制结束：{exc}")
