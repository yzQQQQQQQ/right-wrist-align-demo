#!/usr/bin/env python3
"""用右腕图像连续横移，直到红按钮中心与指尖预计落点重合。"""
import sys

import numpy as np

from wrist_step import (apply_step, fresh_wrist_frame, load_setup, require_fresh,
                        roi_bounds, save_preview, wrist_parser, wrist_session)


def run_alignment(observe, move, *, pixel_tol=2.0, max_steps=100, max_travel_m=0.100):
    """observe returns the measured centres, proposed wrist step and predicted next red centre."""
    if not np.isfinite(pixel_tol) or pixel_tol <= 0 or max_steps < 1 or not 0 < max_travel_m < np.inf:
        raise ValueError("像素容差、步数和累计行程上限必须为正")
    steps = confirmed = 0
    travel = 0.0
    best_error = np.inf
    last_progress_step = 0
    expected_uv = None
    jump_limit = 5.0
    while True:
        red, green, delta, predicted_uv = observe()
        if not all(np.isfinite(v).all() for v in (red, green, delta, predicted_uv)):
            raise ValueError("腕图投影或位移含无效数值")
        error = np.linalg.norm(red - green)
        print(f"已执行 {steps} 步，红圈 {red.round(1)}，绿十字 {green.round(1)}，"
              f"中心距离 {error:.2f} px", flush=True)
        if expected_uv is not None and np.linalg.norm(red - expected_uv) > jump_limit:
            raise RuntimeError("红圈偏离上次观测的预计位置，请检查搜索框内是否仍是同一个按钮")
        if move is None:
            length = 0.0 if error <= pixel_tol else 1000 * np.linalg.norm(delta)
            print(f"仅预览，当前建议横移 {length:.2f} mm。图见 wrist_auto_preview.png")
            return
        if error <= best_error - 0.5:
            best_error = error
            last_progress_step = steps
        if error <= pixel_tol:
            confirmed += 1
            print(f"重合确认 {confirmed}/3", flush=True)
            if confirmed == 3:
                print(f"已对齐，中心距离 {error:.2f} px，累计横移指令 {1000*travel:.1f} mm。")
                return
            expected_uv, jump_limit = red, 5.0
            continue
        confirmed = 0
        if steps - last_progress_step >= 4:
            raise RuntimeError("连续 4 步未比之前的最佳中心距离再缩短 0.5 px，请检查检测和运动方向")
        length = np.linalg.norm(delta)
        if length <= 0:
            raise RuntimeError("中心距离仍超差，但计算出的位移为零")
        if steps >= max_steps or travel + length > max_travel_m + 1e-12:
            raise RuntimeError(f"已达步数或累计行程上限，当前中心距离 {error:.2f} px")
        # Allow segmentation jitter and imperfect tracking, but stop on a switch to a distant red object.
        expected_uv = predicted_uv
        jump_limit = max(5.0, 2.0 + np.linalg.norm(predicted_uv - red))
        print(f"第 {steps + 1} 步，腕系横移 {(delta * 1000).round(2)} mm", flush=True)
        move(delta)
        steps += 1
        travel += length


def check_goal_roi(green, roi):
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (x0 <= green[0] < x1 and y0 <= green[1] < y1):
            raise ValueError("绿十字在搜索框外，请扩大 --roi-frac，让框能容下起点和终点处的整个按钮")


def auto_parser(description):
    parser = wrist_parser(description, "从当前位姿开始连续执行腕系横移")
    parser.add_argument("--tol-px", type=float, default=2.0, help="红圈中心与绿十字的允许距离（默认 2 px）")
    return parser


def auto_setup(parser, args):
    if not 0 < args.tol_px < np.inf:
        parser.error("--tol-px 必须是有限正数")
    return load_setup(parser, args)


def align_wrist(node, sdk, latest, setup, roi_frac, pixel_tol, *, recorder=None):
    frame = None

    def observe():
        nonlocal frame
        frame = fresh_wrist_frame(node, setup.camera, roi_frac, latest)
        # The controller uses image-space tolerance, including below the single-step deadband.
        result, green, delta = setup.measure(frame, 0.0)
        if recorder is not None:
            recorder.observation(frame, green, result.error, delta)
        save_preview(frame, green, "wrist_auto_preview.png")
        check_goal_roi(green, roi_bounds(frame.camera.width, frame.camera.height, roi_frac, setup.camera.get("roi")))
        rotation, origin = setup.handeye[:3, :3], setup.handeye[:3, 3]
        # With fixed orientation the stationary target shifts by -delta in the next wrist frame.
        predicted = frame.camera.project(rotation.T @ (result.target - origin - delta))[0]
        require_fresh(node, frame)
        return frame.uv, green, delta, predicted

    def move(delta):
        require_fresh(node, frame)
        if recorder is not None:
            recorder.move_start(delta)
        try:
            apply_step(sdk, delta)
        except BaseException as exc:
            if isinstance(exc, (TimeoutError, KeyboardInterrupt)):
                print("动作结果未确认，正在请求 MoveIt 停止，请核对实机状态。", file=sys.stderr)
                try:
                    sdk.stop()
                except Exception as stop_exc:
                    print(f"停止请求失败：{stop_exc}", file=sys.stderr)
            if recorder is not None:
                recorder.move_error(delta, exc)
            raise
        if recorder is not None:
            recorder.move_done(delta)

    run_alignment(observe, move if sdk is not None else None, pixel_tol=pixel_tol)


def main():
    parser = auto_parser(__doc__)
    args = parser.parse_args()
    setup = auto_setup(parser, args)
    with wrist_session("right_wrist_auto_align", args.execute, setup.camera) as (node, sdk, latest):
        align_wrist(node, sdk, latest, setup, args.roi_frac, args.tol_px)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断连续微调。")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"连续微调结束：{exc}")
