"""Kamera geometrisi (simulasyon araclari ve degerlendirme icin; NumPy).

Kamera link cercevesi: x ileri, y sol, z yukari (Gazebo). Optik cerceve: x sag, y asagi, z ileri.
p_link = R_LO @ p_opt.  Derinlik goruntusu optik eksen boyunca (z) mesafedir.
"""
import math

import numpy as np

W, H = 320, 240
HFOV = 1.3962634
FX = FY = (W / 2) / math.tan(HFOV / 2)          # 190.68057512399065
CX, CY = (W - 1) / 2, (H - 1) / 2                  # 159.5, 119.5 (Esra'nin replay meta verisiyle ayni)
R_LO = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def backproject(u, v, d):
    """Piksel + z-derinlik -> optik cerceve noktasi (N,3)."""
    u, v, d = np.asarray(u, float), np.asarray(v, float), np.asarray(d, float)
    return np.stack([(u - CX) / FX * d, (v - CY) / FY * d, d], axis=-1)


def project(p_opt):
    p = np.atleast_2d(p_opt)
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = FX * p[:, 0] / z + CX
        v = FY * p[:, 1] / z + CY
    return u, v, z


def cam_to_world(p_opt, cam_xyz, cam_rpy):
    R = rpy_matrix(*cam_rpy) @ R_LO
    return np.atleast_2d(p_opt) @ R.T + np.asarray(cam_xyz, float)


def world_to_cam(p_w, cam_xyz, cam_rpy):
    R = rpy_matrix(*cam_rpy) @ R_LO
    return (np.atleast_2d(p_w) - np.asarray(cam_xyz, float)) @ R
