"""Kinematics of the jaw's Stewart platform, with the geometry of the firmware (jaw_code Config.h).

inverse(pose)    pose (x, y, z, roll, pitch, yaw; mm and rad, absolute as "set position" uses it)
                 -> the six actuator lengths (mm). Same formula as the firmware's Kinematics::inverse.
forward(lengths) the six measured lengths -> the pose that gives them (Gauss-Newton on inverse).

Used to turn the firmware's position report ("Pos - L: ...", jaw_code_v5) into a measured jaw pose.
"""
import numpy as np

BASE_JOINTS = np.array([[215, 147.224, 0], [235, 112.583, 0], [20, -259.808, 0],
                        [-20, -259.808, 0], [-235, 112.583, 0], [-215, 147.224, 0]], float)
PLATFORM_JOINTS = np.array([[20, 147.224, 0], [137.5, -56.292, 0], [117.5, -90.933, 0],
                            [-117.5, -90.933, 0], [-137.5, -56.292, 0], [-20, 147.224, 0]], float)
ROTATION_CENTER = np.array([0.0, 102.0, 83.0])
ACTUATOR_MIN_LENGTH, ACTUATOR_MAX_LENGTH = 378.640, 480.240


def _rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def inverse(pose):
    """Six actuator lengths (mm) for an absolute pose (x, y, z[, roll, pitch, yaw])."""
    p = np.zeros(6); p[:len(pose)] = pose
    world = (PLATFORM_JOINTS - ROTATION_CENTER) @ _rotation(*p[3:]).T + p[:3] + ROTATION_CENTER
    return np.linalg.norm(world - BASE_JOINTS, axis=1)


def forward(lengths, guess=None, translation_only=False, tol=1e-6, max_iter=30):
    """Pose (x, y, z, roll, pitch, yaw) whose actuator lengths are `lengths`.

    guess: starting pose (default: centred, at the height that fits the mean length).
    translation_only: fit x, y, z with the rotations held at the guess's (zero by default) -- a
    least-squares fit of 3 unknowns to 6 lengths, which averages the sensor noise. The controllers
    command translations only, so this is the right choice for their records.
    Returns (pose, rms residual in mm). The residual shows how well six lengths agree with one pose.
    """
    L = np.asarray(lengths, float)
    if guess is None:
        r = np.linalg.norm((PLATFORM_JOINTS - BASE_JOINTS)[:, :2], axis=1).mean()
        guess = [0.0, 0.0, float(np.sqrt(max(L.mean() ** 2 - r ** 2, 1.0))), 0.0, 0.0, 0.0]
    pose = np.zeros(6); pose[:len(guess)] = guess
    n = 3 if translation_only else 6
    for _ in range(max_iter):
        res = inverse(pose) - L
        J = np.empty((6, n))
        for k in range(n):
            d = np.zeros(6); d[k] = 1e-4 if k < 3 else 1e-6
            J[:, k] = (inverse(pose + d) - inverse(pose - d)) / (2 * d[k])
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        pose[:n] += step
        if np.abs(step).max() < tol:
            break
    return pose, float(np.sqrt(np.mean((inverse(pose) - L) ** 2)))


def forward_series(lengths_rows, translation_only=True):
    """forward() for many rows (each row six lengths; rows with a NaN give NaN), each started from the
    previous solution. Returns (poses [n, 6], residuals [n])."""
    rows = np.asarray(lengths_rows, float)
    poses, res, guess = np.full((len(rows), 6), np.nan), np.full(len(rows), np.nan), None
    for i, L in enumerate(rows):
        if np.isfinite(L).all():
            poses[i], res[i] = forward(L, guess, translation_only)
            guess = poses[i]
    return poses, res
