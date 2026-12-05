#!/usr/bin/env python3
"""
3D Kalman-filter tree tracking (AB3DMOT-style) on the auto-generated annotations.

The repo's tracking/ submodule (brian-h-wang/Agile-Track) is private, so the public AB3DMOT
(xinshuoweng/AB3DMOT @ d45e83c, Aug 2020, which Agile-Track was forked from) is used.
Since no trained PointRCNN tree detector was released, "detections" are simulated from the
KITTI labels written by create_3d_annotations.py: Gaussian position noise, random missed
detections and random false positives, limited to the detector range.

Tracker output is written in the AB3DMOT/KITTI tracking format and read back with the repo's
tracker_visualization.tracking.TrackerResults, then scored against the synthetic ground truth.
"""
import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # numba object-mode fallback warnings from AB3DMOT bbox_utils
logging.disable(logging.INFO)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/opt/AB3DMOT")
from AB3DMOT_libs.model import AB3DMOT  # noqa: E402
from tracker_visualization.tracking import TrackerResults  # noqa: E402
from evaluate_annotations import gt_in_kitti_cam  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--noise", type=float, default=0.08, help="detection position noise std (m)")
    ap.add_argument("--p_miss", type=float, default=0.15)
    ap.add_argument("--fp_rate", type=float, default=0.3, help="mean false positives per frame")
    ap.add_argument("--det_range", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    ds = Path(args.dataset)
    trees = np.loadtxt(ds / "gt_trees.txt")
    poses = np.loadtxt(ds / "poses.txt")
    n_frames = len(poses)

    tracker = AB3DMOT(max_age=3, min_hits=3)
    det_err, out_lines, n_dets, n_fp = [], [], 0, 0
    for f in range(n_frames):
        lines = [l.split() for l in open(Path(args.labels) / ("%06d.txt" % f)).read().splitlines() if l.strip()]
        lab = np.array([[float(v) for v in l[8:15]] for l in lines]).reshape(-1, 7)  # h w l x y z ry
        lab = lab[np.hypot(lab[:, 3], lab[:, 5]) < args.det_range]
        lab = lab[rng.random(len(lab)) > args.p_miss]
        dets = lab.copy()
        dets[:, [3, 5]] += rng.normal(0, args.noise, (len(dets), 2))
        dets[:, 1:3] *= rng.uniform(0.9, 1.1, (len(dets), 1))
        n_f = rng.poisson(args.fp_rate)
        fps = np.c_[rng.uniform(0.5, 3, n_f), np.full((n_f, 2), 0.3), rng.uniform(-6, 6, n_f),
                    np.full(n_f, 0.6), rng.uniform(1, args.det_range, n_f), np.zeros(n_f)]
        dets = np.vstack([dets, fps])
        n_dets += len(dets)
        n_fp += n_f
        gt_xyz, _, _ = gt_in_kitti_cam(trees, poses[f])
        for d in dets[: len(lab)]:
            det_err.append(np.min(np.hypot(gt_xyz[:, 0] - d[3], gt_xyz[:, 2] - d[5])))
        # info: [orientation(alpha), type id (2 = Car/obstacle), 2D box x4, score]
        info = np.c_[np.zeros(len(dets)), np.full(len(dets), 2), np.zeros((len(dets), 4)), np.ones(len(dets))]
        trks = tracker.update({"dets": dets, "info": info})
        for d in trks:
            out_lines.append("%d %d Car 0 0 %f %f %f %f %f %f %f %f %f %f %f %f %f" % (
                f, d[7], d[8], d[10], d[11], d[12], d[13], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[14]))
    Path(args.out).write_text("\n".join(out_lines) + "\n")

    # Read the results back with the repo's own parser
    results = TrackerResults.load(args.out)
    trk_err, assign = [], {}
    for f in range(n_frames):
        gt_xyz, _, _ = gt_in_kitti_cam(trees, poses[f])
        for b in results[f]:
            d = np.hypot(gt_xyz[:, 0] - b.x, gt_xyz[:, 2] - b.z)
            k = int(np.argmin(d))
            assign.setdefault(b.track_id, []).append((k, d[k]))
    false_tracks, tracks_per_tree = 0, {}
    for tid, hits in assign.items():
        ks, ds_ = zip(*hits)
        k = max(set(ks), key=ks.count)
        if np.median(ds_) > 0.5:
            false_tracks += 1
            continue
        tracks_per_tree.setdefault(k, []).append(tid)
        trk_err += [d for (kk, d) in hits if kk == k]
    # Trees that came within detector range at some frame
    seen = set()
    for f in range(n_frames):
        gt_xyz, _, _ = gt_in_kitti_cam(trees, poses[f])
        seen |= set(np.flatnonzero((gt_xyz[:, 2] > 0) & (np.hypot(gt_xyz[:, 0], gt_xyz[:, 2]) < args.det_range - 1)))
    covered = len(set(tracks_per_tree) & seen)
    fragments = sum(len(v) - 1 for v in tracks_per_tree.values())
    out = dict(frames=n_frames, detections=n_dets, false_pos_dets=n_fp, tracks=len(assign),
               false_tracks=false_tracks, trees_in_range=len(seen), trees_tracked=covered,
               fragments=fragments, det_err_m=float(np.mean(det_err)), trk_err_m=float(np.mean(trk_err)))
    print("[tracker] frames=%d detections=%d (simulated FPs %d) -> %d tracks written to %s" % (
        n_frames, n_dets, n_fp, len(assign), args.out))
    print("[tracker] trees in range=%d tracked=%d  extra fragments=%d  false tracks=%d" % (
        len(seen), covered, fragments, false_tracks))
    print("[tracker] mean position error: detections %.3f m -> tracks %.3f m" % (out["det_err_m"], out["trk_err_m"]))
    json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
