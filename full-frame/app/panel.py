"""Wrist image decoding, camera intrinsics and button detection from the panel pipeline."""
from dataclasses import dataclass

import numpy as np
from rclpy.time import Time
from scipy import ndimage

from panel_geometry import Camera


MAX_AGE_NS = 500_000_000


def stamp(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds


def stamp_from_header(header):
    return Time.from_msg(header.stamp).nanoseconds


def pixels(msg, depth_unit):
    fmt = {"bgr8": ("u1", 3), "rgb8": ("u1", 3), "32FC1": ("f4", 1), "16UC1": ("u2", 1)}
    if msg.encoding not in fmt:
        raise ValueError("不支持的图像编码 " + msg.encoding)
    dtype, channels = fmt[msg.encoding]
    dtype = np.dtype((">" if msg.is_bigendian else "<") + dtype)
    stride = dtype.itemsize * channels
    if msg.step < msg.width * stride or len(msg.data) < msg.height * msg.step:
        raise ValueError("Image 行步长或数据长度错误")
    a = np.ndarray(
        (msg.height, msg.width, channels),
        dtype,
        buffer=msg.data,
        strides=(msg.step, stride, dtype.itemsize),
    )
    if channels == 3:
        return a[:, :, ::-1] if msg.encoding == "bgr8" else a
    return a[:, :, 0].astype(float) * (depth_unit if msg.encoding == "16UC1" else 1.0)


class ButtonDetectionError(ValueError):
    """The image is valid but does not contain one usable target."""


def centre(rgb, target, roi):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else roi
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("ROI 超出图像尺寸")
    r, g, b = rgb[y0:y1, x0:x1].astype(np.int16).transpose(2, 0, 1)
    if target not in ("B1", "B2"):
        raise ValueError("此目标需要配置 pixel_topic")
    mask = (r > g + 40) & (r > b + 40) if target == "B1" else (g > r + 40) & (g > b + 40)
    labels, _ = ndimage.label(mask)
    area = np.bincount(labels.ravel())[1:]
    if not len(area) or area.max() < 14 or np.sum(area > 0.55 * area.max()) != 1:
        raise ButtonDetectionError("目标不可见或颜色有歧义，检查画面中的红色物体")
    y, x = np.where(labels == area.argmax() + 1)
    if x.min() == 0 or x.max() == x1 - x0 - 1 or y.min() == 0 or y.max() == y1 - y0 - 1:
        raise ButtonDetectionError("目标被搜索区域边界截断")
    return np.array([x0 + (x.min() + x.max()) / 2, y0 + (y.min() + y.max()) / 2])


def camera_from(cfg, img, info):
    manual = cfg.get("intrinsics")
    domain = cfg["image_domain"]
    if manual is None:
        if info is None or info.header.frame_id != img.header.frame_id:
            return None
        if (
            (info.width, info.height) != (img.width, img.height)
            or max(info.binning_x, info.binning_y) > 1
            or info.roi.x_offset
            or info.roi.y_offset
        ):
            raise ValueError("CameraInfo 必须对应当前图像的分辨率和裁剪")
        if domain == "raw":
            return Camera(img.width, img.height, info.k, domain, info.d, info.distortion_model)
        return Camera(
            img.width, img.height, np.asarray(info.p).reshape(3, 4)[:, :3], domain, rect=info.r
        )
    if (manual["width"], manual["height"]) != (img.width, img.height):
        raise ValueError("手填内参与实际图像分辨率不符")
    if domain == "raw":
        return Camera(
            img.width, img.height, manual["K"], domain, manual["D"], manual["distortion_model"]
        )
    return Camera(
        img.width,
        img.height,
        np.asarray(manual["P"]).reshape(3, 4)[:, :3],
        domain,
        rect=manual.get("R"),
    )


@dataclass
class Sample:
    header: object
    camera: Camera
    uv: object
    rgb: object
    measurement: object = None
    measurement_header: object = None
    face_point: object = None
