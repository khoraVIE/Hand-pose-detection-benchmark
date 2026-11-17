"""Alignments between a predicted and a ground-truth frame: point sets (umeyama) and camera trajectories."""

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity / rigid alignment dst ~= s * R @ src + t over matching rows (N, 3). Returns (s, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sgn = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sgn[2, 2] = -1
    r = u @ sgn @ vt
    s = float((d * np.diag(sgn)).sum() / (xs**2).sum() * len(src)) if with_scale else 1.0
    t = mu_d - s * r @ mu_s
    return s, r, t


def rotation_mean(rotations: np.ndarray) -> np.ndarray:
    """Chordal mean of (N, 3, 3) rotations: the nearest rotation to their sum (SVD)."""
    u, _, vt = np.linalg.svd(rotations.sum(axis=0))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def align_poses(pred: np.ndarray, gt: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Rigid / similarity alignment of a (N, 4, 4) pose trajectory onto another: gt ~= s * R @ pred + t.

    R is the chordal mean of the per-frame rotation offsets (gt_R @ pred_R^T), so it is well conditioned
    even when the camera barely moves; s and t are then fitted on the camera centres.
    """
    r = rotation_mean(np.einsum("nij,nkj->nik", gt[:, :3, :3], pred[:, :3, :3]))
    p = (r @ pred[:, :3, 3].T).T
    g = gt[:, :3, 3]
    mu_p, mu_g = p.mean(0), g.mean(0)
    s = float(((g - mu_g) * (p - mu_p)).sum() / max(((p - mu_p) ** 2).sum(), 1e-12)) if with_scale else 1.0
    return s, r, mu_g - s * mu_p
