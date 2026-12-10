"""Optical and wrist geometry for lateral alignment. Distances are in metres."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("方向向量无效")
    return v / length


def rotation_matrix(values):
    r = np.asarray(values, dtype=float).reshape(3, 3)
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(r), 1.0, atol=1e-4
    ):
        raise ValueError("旋转矩阵无效")
    return r


def read_transform(spec, directory):
    """Only an explicitly selected T_parent_from_optical is accepted."""
    if "file" in spec:
        data = json.loads((Path(directory) / spec["file"]).read_text())
        for key in spec["key_path"]:
            data = data[key]
    else:
        data = spec["matrix"]
    t = np.asarray(data, dtype=float).reshape(4, 4).copy()
    rotation_matrix(t[:3, :3])
    if not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
        raise ValueError("手眼矩阵不是有限的齐次刚体变换")
    t[:3, 3] *= {"m": 1.0, "mm": 0.001}[spec["translation_unit"]]
    return t


class Camera:
    def __init__(self, width, height, matrix, domain, distortion=(), model="plumb_bob", rect=None):
        self.width, self.height = width, height
        self.k = np.ascontiguousarray(matrix, dtype=float).reshape(3, 3)
        self.domain, self.model = domain, model
        self.d = np.asarray(distortion, dtype=float).ravel()
        self.rect = rotation_matrix(np.eye(3) if rect is None else rect)
        if domain not in ("raw", "rectified") or min(width, height, self.k[0, 0], self.k[1, 1]) <= 0:
            raise ValueError("请核对相机分辨率、焦距和 image_domain")
        if not np.isfinite(self.k).all() or not np.isfinite(self.d).all():
            raise ValueError("相机内参含无效数值")
        if domain == "raw":
            counts = {"plumb_bob": (4, 5), "rational_polynomial": (8, 12, 14), "equidistant": (4,)}
            if len(self.d) not in counts.get(model, ()):
                raise ValueError("原图需要相匹配的 K、D 和畸变模型")

    def rays(self, pixels):
        uv = np.ascontiguousarray(pixels, dtype=float).reshape(-1, 1, 2)
        if self.domain == "raw":
            undistort = (
                cv2.fisheye.undistortPoints if self.model == "equidistant" else cv2.undistortPoints
            )
            xy = undistort(uv, self.k, self.d).reshape(-1, 2)
        else:
            xy = (uv.reshape(-1, 2) - self.k[:2, 2]) / [self.k[0, 0], self.k[1, 1]]
        directions = np.column_stack((xy, np.ones(len(xy))))
        # Keep a unit Z component in the depth image axes for axial depth unprojection.
        return directions @ self.rect if self.domain == "rectified" else directions

    def project(self, points):
        xyz = np.asarray(points, dtype=float).reshape(-1, 3)
        camera_xyz = xyz @ self.rect.T if self.domain == "rectified" else xyz
        ok = np.isfinite(camera_xyz).all(axis=1) & (camera_xyz[:, 2] > 1e-8)
        uv = np.full((len(xyz), 2), np.nan)
        if not ok.any():
            return uv
        good = np.ascontiguousarray(camera_xyz[ok]).reshape(-1, 1, 3)
        if self.domain == "raw":
            project = cv2.fisheye.projectPoints if self.model == "equidistant" else cv2.projectPoints
            uv[ok] = project(good, np.zeros(3), np.zeros(3), self.k, self.d)[0].reshape(-1, 2)
        else:
            coords = good.reshape(-1, 3) @ self.k.T
            uv[ok] = coords[:, :2] / coords[:, 2, None]
        return uv

    def unproject(self, pixels, depths, metric):
        directions = self.rays(pixels)
        if metric == "range":
            directions /= np.linalg.norm(directions, axis=1)[:, None]
        elif metric != "z":
            raise ValueError("depth_metric 应为 z 或 range")
        return directions * np.asarray(depths).reshape(-1, 1)


def intersect(origin, direction, p, n):
    dot = n @ direction
    if abs(dot) < 0.12:
        raise ValueError("射线或进给轴与面板近乎平行")
    distance = float(n @ (p - origin) / dot)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("交点在射线后方或原点")
    return origin + distance * direction, distance


@dataclass
class Alignment:
    target: np.ndarray
    landing: np.ndarray
    ray_distance: float
    gap: float

    @property
    def error(self):
        return self.target - self.landing


def intersections(p_w, n_w, optical_origin_w, direction_w, fingertip_w, axis_w):
    n = unit(n_w)
    u, lam = intersect(optical_origin_w, unit(direction_w), p_w, n)
    a, s = intersect(fingertip_w, unit(axis_w), p_w, n)
    return Alignment(u, a, lam, s)
