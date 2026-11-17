"""Pose metrics against device tracking: per-clip scores and their average over clips.

`score_clip` is the whole protocol for one clip; the functions above it are its parts. All metrics are unfiltered:
every frame with finite ground truth and a prediction counts. Definitions are in the README ("Metrics").
"""

from typing import Any

import numpy as np

from data_provider.base import GroundTruth
from pose_format import ClipPose
from utils.alignment import align_poses, umeyama

RPE_FRAMES = 30
INTRINSICS_KEYS = ("fx", "fy", "cx", "cy", "width", "height")


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Per-frame Procrustes-aligned MPJPE in metres, averaged over frames with >= 4 finite joints in both."""
    errs = []
    for p, g in zip(pred, gt, strict=True):
        ok = np.isfinite(p).all(1) & np.isfinite(g).all(1)
        if ok.sum() < 4:
            continue
        s, r, t = umeyama(p[ok], g[ok], with_scale=True)
        errs.append(np.linalg.norm((s * (r @ p[ok].T).T + t) - g[ok], axis=1).mean())
    return float(np.mean(errs)) if errs else float("nan")


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean joint error over finite joints, metres."""
    ok = np.isfinite(pred).all(-1) & np.isfinite(gt).all(-1)
    return float(np.linalg.norm(pred - gt, axis=-1)[ok].mean()) if ok.any() else float("nan")


def to_camera(joints_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """(T, 21, 3) world joints and (T, 4, 4) camera-to-world -> the joints in each frame's camera axes."""
    w2c = np.linalg.inv(c2w)
    return np.einsum("nij,nkj->nki", w2c[:, :3, :3], joints_world) + w2c[:, None, :3, 3]


def in_image(points_cam: np.ndarray, intrinsics: dict[str, Any] | None) -> np.ndarray:
    """(N, 3) camera-space points -> bool mask of those projecting inside the image (90-degree FOV if no intrinsics)."""
    x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        if intrinsics and all(k in intrinsics for k in INTRINSICS_KEYS):
            u, v = intrinsics["fx"] * x / z + intrinsics["cx"], intrinsics["fy"] * y / z + intrinsics["cy"]
            inside = (u >= 0) & (u < intrinsics["width"]) & (v >= 0) & (v < intrinsics["height"])
        else:
            inside = (np.abs(x / z) <= 1) & (np.abs(y / z) <= 1)
    return inside & (z > 0.02) & np.isfinite(points_cam).all(1)


def hand_boxes(joints_cam: np.ndarray, k: dict[str, Any], min_inside: float = 0.5) -> np.ndarray:
    """(T, 21, 3) camera-space joints -> (T, 4) image boxes x0, y0, x1, y1 in pixels, clipped to the image.

    A frame has a box when the hand is in front of the camera and at least `min_inside` of its joints project
    inside the image; other frames are NaN. Predicted and ground-truth boxes are made the same way.
    """
    boxes = np.full((len(joints_cam), 4), np.nan)
    z = joints_cam[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = k["fx"] * joints_cam[..., 0] / z + k["cx"]
        v = k["fy"] * joints_cam[..., 1] / z + k["cy"]
    inside = (z > 0.02) & (u >= 0) & (u < k["width"]) & (v >= 0) & (v < k["height"])
    # A joint a source does not track (Aria has no thumb base) is NaN and left out; a hand needs 15 of its 21.
    known = np.isfinite(joints_cam).all(2)
    with np.errstate(invalid="ignore"):
        has = (
            (known.sum(1) >= 15) & ((z > 0.02) | ~known).all(1) & ((inside & known).sum(1) >= min_inside * known.sum(1))
        )
    if has.any():
        x0, x1 = np.clip(np.nanmin(u[has], 1), 0, k["width"]), np.clip(np.nanmax(u[has], 1), 0, k["width"])
        y0, y1 = np.clip(np.nanmin(v[has], 1), 0, k["height"]), np.clip(np.nanmax(v[has], 1), 0, k["height"])
        boxes[has] = np.stack([x0, y0, x1, y1], axis=1)
    return boxes


def average_precision(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray, iou_min: float = 0.5) -> float:
    """AP at one IoU for one hand side: (T, 4) predicted boxes with (T,) confidence vs (T, 4) ground-truth boxes.

    One box per frame and side at most, so a detection is a true positive when the frame has a ground-truth box
    and the two overlap by at least `iou_min`; a detection on a frame without ground truth is a false positive.
    The precision-recall curve is integrated over all operating points (VOC 2010), ranking by confidence.
    NaN when the clip has no ground-truth box for this side.
    """
    has_gt = np.isfinite(gt).all(1)
    if not has_gt.any():
        return float("nan")
    has_pred = np.isfinite(pred).all(1) & (conf > 0)
    if not has_pred.any():
        return 0.0
    inter_w = np.clip(np.minimum(pred[:, 2], gt[:, 2]) - np.maximum(pred[:, 0], gt[:, 0]), 0, None)
    inter_h = np.clip(np.minimum(pred[:, 3], gt[:, 3]) - np.maximum(pred[:, 1], gt[:, 1]), 0, None)
    inter = inter_w * inter_h
    union = (
        (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]) + (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) - inter
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(has_gt & has_pred, inter / union, 0.0)
    order = np.argsort(-conf[has_pred], kind="stable")
    tp = (iou[has_pred][order] >= iou_min).astype(float)
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = cum_tp / has_gt.sum()
    precision = cum_tp / (cum_tp + cum_fp)
    # Monotone precision envelope, then the area under recall.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall_steps = np.diff(np.r_[0.0, recall])
    return float((envelope * recall_steps).sum())


def camera_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """ATE (rigid and similarity), fitted scale, RPE over 1 s, rotation error after rigid alignment."""
    p, g = pred[:, :3, 3], gt[:, :3, 3]
    out: dict[str, float] = {}
    for key, with_scale in (("cam_ate_m", False), ("cam_ate_scaled_m", True)):
        s, r, t = align_poses(pred, gt, with_scale)
        aligned = s * (r @ p.T).T + t
        out[key] = float(np.sqrt(((aligned - g) ** 2).sum(1).mean()))
        if with_scale:
            out["cam_scale"] = s
        else:
            rots = [
                np.degrees(np.arccos(np.clip((np.trace((r @ pred[i, :3, :3]).T @ gt[i, :3, :3]) - 1) / 2, -1, 1)))
                for i in range(len(pred))
            ]
            out["cam_rot_err_deg"] = float(np.mean(rots))
    d = RPE_FRAMES
    if len(pred) > d:
        rel_p = np.einsum("nij,njk->nik", np.linalg.inv(pred[:-d]), pred[d:])
        rel_g = np.einsum("nij,njk->nik", np.linalg.inv(gt[:-d]), gt[d:])
        out["cam_rpe_1s_m"] = float(np.linalg.norm(rel_p[:, :3, 3] - rel_g[:, :3, 3], axis=1).mean())
    out["cam_path_len_gt_m"] = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
    out["cam_path_len_pred_m"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return out


def score_clip(pose: ClipPose, gt: GroundTruth) -> dict[str, float]:
    """Every metric for one clip: a prediction against the device's tracking."""
    # Align timelines: both at 30 fps in practice; resample the ground truth by nearest frame otherwise.
    t = pose.n_frames
    idx = np.clip(np.round(np.arange(t) / pose.fps * gt.fps).astype(int), 0, None)
    out: dict[str, float] = {}
    pred_c2w = pose.camera_to_world

    gt_c2w, align = None, None
    if gt.camera_to_world is not None:
        gt_c2w = gt.camera_to_world[np.minimum(idx, len(gt.camera_to_world) - 1)]
        out.update(camera_metrics(pred_c2w, gt_c2w))
        gravity = pose.extras.get("gravity_world")
        if gravity is not None:
            # Both ups in each frame's own camera axes (the device world is gravity-aligned with +y up), so no
            # world alignment is involved.
            up_pred = np.einsum("tji,j->ti", pred_c2w[:, :3, :3], np.asarray(gravity, dtype=np.float64))
            up_gt = gt_c2w[:, 1, :3]  # R_cw @ [0, 1, 0] = the second row of R_wc
            cosine = np.clip(np.einsum("ti,ti->t", up_pred, up_gt), -1.0, 1.0)
            out["gravity_err_deg"] = float(np.median(np.degrees(np.arccos(cosine))))
        # World-frame hands are compared after the rigid camera alignment (centres + axes).
        _, r, tr = align_poses(pred_c2w, gt_c2w, with_scale=False)
        align = np.eye(4)
        align[:3, :3], align[:3, 3] = r, tr

    pa, ra, cam, ga, scored, det_ap = [], [], [], [], [], []
    vis_pa, vis_cam, vis_ra, vis_frac = [], [], [], []
    k = pose.intrinsics if pose.intrinsics and all(key in pose.intrinsics for key in INTRINSICS_KEYS) else None
    for side in ("left", "right"):
        g = getattr(gt, side)
        if g is None:
            continue
        g = g[np.minimum(idx, len(g) - 1)]
        p = getattr(pose, side).joints_world
        ok = np.isfinite(p).all((1, 2)) & np.isfinite(g[:, 0]).all(1)
        scored.append(ok)
        if gt_c2w is not None and k is not None:
            # Hand detection: the predicted hand as an image box (confidence = the track's), vs the device's.
            conf = np.asarray(getattr(pose, side).confidence, dtype=np.float64).reshape(len(p), -1).max(1)
            boxes_p = hand_boxes(to_camera(p, pred_c2w), k)
            boxes_g = hand_boxes(to_camera(g, gt_c2w), k)
            det_ap.append(average_precision(boxes_p, conf, boxes_g))
        if not ok.any():
            continue
        pa.append(pa_mpjpe(p[ok], g[ok]))
        if gt_c2w is not None and align is not None:
            p_cam, g_cam = to_camera(p, pred_c2w), to_camera(g, gt_c2w)
            cam.append(mpjpe(p_cam[ok], g_cam[ok]))
            ra.append(mpjpe(p_cam[ok] - p_cam[ok, :1], g_cam[ok] - g_cam[ok, :1]))
            p_w = np.einsum("ij,nkj->nki", align[:3, :3], p) + align[:3, 3]
            ga.append(mpjpe(p_w[ok], g[ok]))
            vis = ok & in_image(g_cam[:, 0], pose.intrinsics)
            vis_frac.append(float(vis[ok].mean()))
            if vis.any():
                vis_pa.append(pa_mpjpe(p[vis], g[vis]))
                vis_cam.append(mpjpe(p_cam[vis], g_cam[vis]))
                vis_ra.append(mpjpe(p_cam[vis] - p_cam[vis, :1], g_cam[vis] - g_cam[vis, :1]))
        else:
            # No ground-truth camera: wrist-relative error after one rigid fit of the clip's hand points.
            try:
                _, r, tr = umeyama(p[ok].reshape(-1, 3), g[ok].reshape(-1, 3), with_scale=False)
            except np.linalg.LinAlgError:
                continue  # a degenerate fit (hands metres away on a broken pose scale): no RA for this side
            p_fit = np.einsum("ij,nkj->nki", r, p) + tr
            ra.append(mpjpe(p_fit[ok] - p_fit[ok, :1], g[ok] - g[ok, :1]))
    out["hand_pa_mpjpe_mm"] = float(np.nanmean(pa)) * 1000 if pa else float("nan")
    out["hand_ra_mpjpe_mm"] = float(np.nanmean(ra)) * 1000 if ra else float("nan")
    if cam:
        out["hand_cam_mpjpe_mm"] = float(np.nanmean(cam)) * 1000
        out["hand_ga_mpjpe_mm"] = float(np.nanmean(ga)) * 1000
        out["hand_gt_visible"] = float(np.mean(vis_frac)) if vis_frac else 0.0
        if vis_pa:
            out["hand_pa_mpjpe_vis_mm"] = float(np.nanmean(vis_pa)) * 1000
            out["hand_cam_mpjpe_vis_mm"] = float(np.nanmean(vis_cam)) * 1000
            out["hand_ra_mpjpe_vis_mm"] = float(np.nanmean(vis_ra)) * 1000
    out["hand_frames_scored"] = float(np.mean(np.any(scored, axis=0))) if scored else 0.0
    if det_ap:
        out["hand_det_map"] = float(np.nanmean(det_ap)) if np.isfinite(det_ap).any() else float("nan")
    if pose.extras.get("camera_coverage") is not None:
        out["camera_coverage"] = float(pose.extras["camera_coverage"])
    return out


def aggregate(per_clip: list[dict[str, float]]) -> dict[str, float]:
    """Input: per-clip metrics. Output: the mean of every metric across the clips that have it (NaN ignored)."""
    names = sorted({k for m in per_clip for k in m})
    out = {}
    for name in names:
        values = [m[name] for m in per_clip if name in m and np.isfinite(m[name])]
        out[name] = float(np.mean(values)) if values else float("nan")
    return out
