#!/usr/bin/env python3
"""One lateral correction from the current right-wrist pose using a measured cap gap."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from panel_geometry import intersections, read_transform, unit


def measure_step(frame, handeye, tcp, axis, gap_m, tolerance_m, *, max_step_m=0.001):
    if not np.isfinite(gap_m) or gap_m <= 0 or not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("请核对实测正间隙和对准阈值")
    if not np.isfinite(max_step_m) or max_step_m <= 0:
        raise ValueError("单步上限必须是有限正数")
    axis = unit(axis)
    landing = tcp + gap_m * axis
    rot, origin = handeye[:3, :3], handeye[:3, 3]
    direction = rot @ frame.camera.rays(frame.uv)[0]
    result = intersections(landing, -axis, origin, direction, tcp, axis)
    green = frame.camera.project(rot.T @ (result.landing - origin))[0]
    if not (0 <= green[0] < frame.camera.width and 0 <= green[1] < frame.camera.height):
        raise ValueError("工具预计落点在画面外，请核对间隙、TCP 和外参")
    error = result.error - axis * (axis @ result.error)
    length = np.linalg.norm(error)
    delta = error * min(0.8, max_step_m / length) if length > tolerance_m else np.zeros(3)
    return result, green, delta


def apply_step(sdk, delta):
    if np.any(delta):
        sdk.movel("right", delta.tolist(), 0.05, 0.05)


def subscribe_wrist(node, cfg):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    latest = {}
    node.create_subscription(Image, cfg["rgb"], lambda msg: latest.update(image=msg), qos_profile_sensor_data)
    if cfg.get("intrinsics") is None:
        node.create_subscription(CameraInfo, cfg["info"], lambda msg: latest.update(info=msg), qos_profile_sensor_data)
    return latest


def roi_bounds(width, height, roi_frac, configured):
    if roi_frac is None:
        return configured
    return np.rint(np.array(roi_frac) * [width, height, width, height]).astype(int)


def fresh_wrist_frame(node, cfg, roi_frac, latest=None):
    import rclpy
    from panel import ButtonDetectionError, MAX_AGE_NS, Sample, camera_from, centre, pixels, stamp

    if latest is None:
        latest = subscribe_wrist(node, cfg)
    after = node.get_clock().now().nanoseconds
    deadline = time.monotonic() + 6
    previous = None
    last_detection_error = None
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        img = latest.get("image")
        if img is None or stamp(img) <= after:
            continue
        if not 0 <= node.get_clock().now().nanoseconds - stamp(img) <= MAX_AGE_NS:
            continue
        if img.header.frame_id != cfg["optical_frame"]:
            raise ValueError("腕图 frame_id 与标定光学系不符：" + img.header.frame_id)
        cam = camera_from(cfg, img, latest.get("info"))
        if cam is None:
            continue
        after = stamp(img)
        rgb = pixels(img, 1.0)
        if rgb.ndim != 3:
            raise ValueError("需要 rgb8 或 bgr8 腕图")
        roi = roi_bounds(img.width, img.height, roi_frac, cfg.get("roi"))
        try:
            uv = centre(rgb, "B1", roi)
        except ButtonDetectionError as exc:
            # Wait at the current pose. A missed frame breaks the stability sequence.
            previous = None
            last_detection_error = exc
            continue
        if previous is not None and np.linalg.norm(uv - previous) <= 2:
            return Sample(img.header, cam, uv, rgb)
        previous = uv
    if last_detection_error is not None:
        raise TimeoutError(f"6 秒内未重新取得两帧稳定红钮图像，最近一次拒绝原因：{last_detection_error}")
    raise TimeoutError("未取得两帧中心稳定的红按钮腕图，请核对相机话题、内参、时钟或 ROI")


def wrist_parser(description, execute_help):
    parser = argparse.ArgumentParser(description=description)
    config_dir = Path(__file__).resolve().parents[1] / "config"
    parser.add_argument("--config", type=Path, default=config_dir / "wrist.yaml")
    parser.add_argument("--report", type=Path, default=config_dir / "right_handeye_report.json")
    parser.add_argument("--gap-mm", type=float, help="指尖沿进给轴到按钮帽面的实测间隙，毫米；帽面须近似垂直于工具轴")
    parser.add_argument("--step-mm", type=float, help="本次横移长度上限（mm），默认 1 mm，受 motion.step_m 限制")
    parser.add_argument("--roi-frac", type=float, nargs=4, metavar=("X0","Y0","X1","Y1"),
                        help="红按钮搜索框，占原图宽高的比例；省略时取配置中的 wrist.roi")
    parser.add_argument("--execute", action="store_true", help=execute_help)
    return parser


@dataclass
class WristSetup:
    camera: dict
    handeye: np.ndarray
    tcp: np.ndarray
    axis: np.ndarray
    gap_m: float
    tolerance_m: float
    step_m: float

    def measure(self, frame, tolerance_m):
        return measure_step(frame, self.handeye, self.tcp, self.axis, self.gap_m, tolerance_m,
                            max_step_m=self.step_m)


def load_setup(parser, args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    limit_mm = 1000 * float(cfg["motion"].get("step_m", 0.001))
    if not np.isfinite(limit_mm) or limit_mm <= 0:
        parser.error("配置中的 motion.step_m 必须是有限正数，单位 m")
    step_mm = min(1.0, limit_mm) if args.step_mm is None else args.step_mm
    if not 0 < step_mm <= limit_mm:
        parser.error(f"--step-mm 必须大于 0 且不超过当前配置的 {limit_mm:g} mm")
    if args.roi_frac is not None:
        x0, y0, x1, y1 = args.roi_frac
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            parser.error("--roi-frac 需要 0 到 1 之间且顺序正确的四个边界")
    gap_mm = args.gap_mm
    if gap_mm is None:
        gap_mm = float(input("确认按钮帽面近似垂直于工具轴。当前实际指尖沿轴到帽面的间隙 (mm)："))
    if not np.isfinite(gap_mm) or gap_mm <= 0:
        parser.error("间隙须是实测正数，单位 mm")
    camera = cfg["wrist"]
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if (cfg["arm"] != "right" or report.get("arm") != "right" or report.get("parent_frame") != "right_arm_link7"
            or not camera.get("optical_frame") or report.get("camera_image_frame") != camera["optical_frame"]):
        parser.error("需要与右腕图像光学系匹配的 right_arm_link7 手眼报告")
    handeye = read_transform({"matrix": report["T_wrist_from_camera"],
                              "translation_unit": report["translation_unit"]}, args.report.parent)
    tool = cfg["tool"]
    if tool.get("frame"):
        parser.error("本入口使用 link7 下固定的 tool.tcp_m；请将实际工具点换算后填入配置副本")
    tcp = np.asarray([0, 0, 0.120] if tool.get("tcp_m") is None else tool["tcp_m"], dtype=float)
    if tcp.shape != (3,) or not np.isfinite(tcp).all():
        parser.error("tool.tcp_m 必须是三个有限数，单位 m")
    axis = unit(tool["axis"])
    tolerance = float(cfg["motion"]["lateral_tol_m"])
    if args.execute and gap_mm / 1000 < cfg["motion"]["gap_m"]:
        parser.error("当前指尖间隙小于配置中的预留间隙")
    return WristSetup(camera, handeye, tcp, axis, gap_mm / 1000, tolerance, step_mm / 1000)


@contextmanager
def wrist_session(node_name, execute, camera):
    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node(node_name)
    try:
        sdk_context = nullcontext()
        if execute:
            from native_arm import NativeArm
            sdk_context = NativeArm()
        with sdk_context as sdk:
            yield node, sdk, subscribe_wrist(node, camera)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def save_preview(frame, green, filename):
    view = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    cv2.circle(view, tuple(np.rint(frame.uv).astype(int)), 8, (0, 0, 255), 2)
    cv2.drawMarker(view, tuple(np.rint(green).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
    if not cv2.imwrite(str(filename), view):
        raise OSError(f"无法写入 {filename}")


def require_fresh(node, frame):
    import rclpy
    from panel import MAX_AGE_NS, stamp_from_header

    age = node.get_clock().now().nanoseconds - stamp_from_header(frame.header)
    if not rclpy.ok() or not 0 <= age <= MAX_AGE_NS:
        raise RuntimeError("腕图已过期或 ROS 已关闭")


def main():
    parser = wrist_parser(__doc__, "按新取腕图执行至多一次横移")
    args = parser.parse_args()
    setup = load_setup(parser, args)
    with wrist_session("right_wrist_single_step", args.execute, setup.camera) as (node, sdk, latest):
        frame = fresh_wrist_frame(node, setup.camera, args.roi_frac, latest)
        result, green, delta = setup.measure(frame, setup.tolerance_m)
        preview = Path("wrist_step_preview.png")
        save_preview(frame, green, preview)
        print(f"红点 uv={frame.uv.round(1)}，绿十字 uv={green.round(1)}；腕系面内误差 "
              f"{(result.error*1000).round(2)} mm，本次位移 {(delta*1000).round(2)} mm"
              f"（长度 {1000*np.linalg.norm(delta):.2f} mm，上限 {1000*setup.step_m:g} mm）。图：{preview}")
        if sdk is not None:
            require_fresh(node, frame)
            apply_step(sdk, delta)
            print("单步结束。" if np.any(delta) else "已在配置容差内，本次位移为零。")
        else:
            print("仅预览。")


if __name__ == "__main__":
    main()
