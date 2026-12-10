"""Record wrist-camera frames on a ROS executor independent of the motion controller."""
from threading import Event, Thread
import time

import cv2
import numpy as np

from wrist_step import roi_bounds


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class Capture:
    def __init__(self, setup, roi_frac, fps, origin_ns, media):
        if not np.isfinite(fps) or not 0 < fps <= 120:
            raise ValueError("录像采样率必须在 (0, 120] fps 内")
        self.setup = setup
        self.roi_frac = roi_frac
        self.period_ns = round(1_000_000_000 / fps)
        self.origin_ns = int(origin_ns)
        self.media = media
        self.last_slot = -1
        self.last_recorded_at = None
        self.last_tf_ns = self.origin_ns - 1
        self.poses = []
        self.stats = dict(images_received=0, frames_sampled=0, frames_throttled=0,
                          frames_out_of_time=0, frames_without_red=0, frames_without_green=0,
                          decision_frames=0)
        self._ready = Event()
        self._stop = Event()
        self._error = None
        self._node = self._executor = self._thread = None
        self._info = self._tf_listener = self._tf_buffer = None

    def start(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        from tf2_ros import Buffer, TransformListener

        if self._node is not None or self._stop.is_set():
            raise RuntimeError("录像对象已启动或已关闭")
        self._node = rclpy.create_node("right_wrist_report_camera")
        try:
            cfg = self.setup.camera
            self._node.create_subscription(Image, cfg["rgb"], self._image, qos_profile_sensor_data)
            if cfg.get("intrinsics") is None:
                self._node.create_subscription(CameraInfo, cfg["info"], self._camera_info,
                                               qos_profile_sensor_data)
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self._node, spin_thread=False)
            self._executor = SingleThreadedExecutor(context=self._node.context)
            self._executor.add_node(self._node)
            self._thread = Thread(name="wrist-video", target=self._spin, daemon=True)
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _spin(self):
        try:
            while not self._stop.is_set():
                if not self._node.context.ok():
                    raise RuntimeError("ROS 上下文已关闭")
                self._executor.spin_once(timeout_sec=0.1)
        except Exception as exc:
            if not self._stop.is_set():
                self._error = exc
        finally:
            self._ready.set()

    def _camera_info(self, msg):
        self._info = msg

    def _image(self, msg):
        from panel import MAX_AGE_NS, camera_from, centre, pixels

        self.stats["images_received"] += 1
        t_ns = stamp_ns(msg.header.stamp)
        now_ns = self._node.get_clock().now().nanoseconds
        if t_ns < self.origin_ns or not 0 <= now_ns - t_ns <= MAX_AGE_NS:
            self.stats["frames_out_of_time"] += 1
            return
        cfg = self.setup.camera
        if msg.header.frame_id != cfg["optical_frame"]:
            raise ValueError(f"录像腕图的坐标系与配置不一致：{msg.header.frame_id}")
        slot = (t_ns - self.origin_ns) // self.period_ns
        if slot <= self.last_slot:
            self.stats["frames_throttled"] += 1
            return
        self.last_slot = slot
        rgb = pixels(msg, 1.0)
        if rgb.ndim != 3:
            raise ValueError("录像腕图需要 rgb8 或 bgr8 编码")
        roi = roi_bounds(msg.width, msg.height, self.roi_frac, cfg.get("roi"))
        try:
            red = centre(rgb, "B1", roi)
        except ValueError:
            red = None
        camera = camera_from(cfg, msg, self._info)
        green = None
        if camera is not None:
            landing = self.setup.tcp + self.setup.gap_m * self.setup.axis
            rotation, origin = self.setup.handeye[:3, :3], self.setup.handeye[:3, 3]
            uv = camera.project(rotation.T @ (landing - origin))[0]
            if 0 <= uv[0] < camera.width and 0 <= uv[1] < camera.height:
                green = uv
        self.media.add_frame((t_ns - self.origin_ns) / 1e9, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                             red, green)
        self.stats["frames_sampled"] += 1
        self.stats["frames_without_red"] += int(red is None)
        self.stats["frames_without_green"] += int(green is None)
        self.last_recorded_at = time.monotonic()
        self._ready.set()
        self._read_pose(now_ns, MAX_AGE_NS)

    def _read_pose(self, now_ns, max_age_ns):
        from rclpy.time import Time
        from tf2_ros import TransformException

        try:
            pose = self._tf_buffer.lookup_transform("body_link", "right_arm_link7", Time())
        except TransformException:
            return
        t_ns = stamp_ns(pose.header.stamp)
        if t_ns <= self.last_tf_ns or not 0 <= now_ns - t_ns <= max_age_ns:
            return
        trans = pose.transform.translation
        xyz = 1000 * np.array([trans.x, trans.y, trans.z], dtype=float)
        if np.isfinite(xyz).all():
            self.poses.append(dict(t=(t_ns - self.origin_ns) / 1e9, xyz_mm=xyz.tolist()))
            self.last_tf_ns = t_ns

    def wait_ready(self, timeout_s=6.0):
        if not self._ready.wait(timeout_s):
            raise TimeoutError("录像未收到新腕图，请检查腕部相机话题、时间戳和 ROS 时钟")
        self.check()
        if self.last_recorded_at is None:
            raise RuntimeError("录像线程已退出，尚未写入腕图")

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"腕部连续录像失败：{self._error}") from self._error
        if self._thread is not None and self.last_recorded_at is not None:
            if time.monotonic() - self.last_recorded_at > max(2.0, 3 * self.period_ns / 1e9):
                raise TimeoutError("腕部连续录像中断，请检查腕部图像时间戳或存储")

    def keyframe(self, frame, green):
        """Persist the exact controller input, even between the regular capture slots."""
        self.check()
        t_ns = stamp_ns(frame.header.stamp)
        if t_ns < self.origin_ns or frame.header.frame_id != self.setup.camera["optical_frame"]:
            raise ValueError("控制关键帧时钟或坐标系与录像配置不一致")
        t = (t_ns - self.origin_ns) / 1e9
        self.media.add_frame(t, cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
                             frame.uv, green, keyframe=True)
        self.stats["decision_frames"] += 1
        return t

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join()
        self._thread = None
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        self._tf_listener = self._tf_buffer = None
