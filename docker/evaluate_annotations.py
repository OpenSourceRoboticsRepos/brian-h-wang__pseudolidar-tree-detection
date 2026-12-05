#!/usr/bin/env python3
"""
Compare the KITTI labels written by create_3d_annotations.py with the synthetic ground truth
(gt_trees.txt + poses.txt). Prints per-run precision/recall and box errors, and writes a
JSON summary for run_demo.sh.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointcloud_annotation.dataset import Pose, transform_points  # noqa: E402


def gt_in_kitti_cam(trees, pose_row):
    """GT trunk centres in KITTI camera coords (x right, y down, z forward) for one frame."""
    pose = Pose(pose_row[1:4], pose_row[4:])
    base = np.c_[trees[:, 0], trees[:, 1], np.zeros(len(trees))]
    loc = transform_points(base, pose.world_to_local_transform())  # x fwd, y left, z up
    return np.c_[-loc[:, 1], -loc[:, 2], loc[:, 0]], trees[:, 3], 2 * trees[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--match_dist", type=float, default=0.3)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    ds = Path(args.dataset)
    trees = np.loadtxt(ds / "gt_trees.txt")
    poses = np.loadtxt(ds / "poses.txt")
    n_tp = n_fp = n_fn = 0
    c_err, h_err, w_err = [], [], []
    for i in range(len(poses)):
        gt_xyz, gt_h, gt_w = gt_in_kitti_cam(trees, poses[i])
        # Same filter as Dataset.write_kitti_annotations: in front of camera, |x| (and y) within 15 m
        expect = (gt_xyz[:, 2] > 0) & (np.hypot(gt_xyz[:, 0], gt_xyz[:, 1]) <= 15)
        lines = [l.split() for l in open(Path(args.labels) / ("%06d.txt" % i)).read().splitlines() if l.strip()]
        lab = np.array([[float(v) for v in l[8:15]] for l in lines]).reshape(-1, 7)  # h w l x y z ry
        used = set()
        for j in np.flatnonzero(expect):
            if len(lab) == 0:
                n_fn += 1
                continue
            d = np.hypot(lab[:, 3] - gt_xyz[j, 0], lab[:, 5] - gt_xyz[j, 2])
            k = int(np.argmin(d))
            if d[k] < args.match_dist and k not in used:
                used.add(k)
                n_tp += 1
                c_err.append(d[k])
                h_err.append(abs(lab[k, 0] - gt_h[j]))
                w_err.append(abs(lab[k, 1] - gt_w[j]))
            else:
                n_fn += 1
        n_fp += len(lab) - len(used)
    prec = n_tp / max(n_tp + n_fp, 1)
    rec = n_tp / max(n_tp + n_fn, 1)
    out = dict(frames=len(poses), tp=n_tp, fp=n_fp, fn=n_fn, precision=prec, recall=rec,
               center_err_m=float(np.mean(c_err)), height_err_m=float(np.mean(h_err)),
               width_err_m=float(np.mean(w_err)))
    print("[eval-annot] frames=%d boxes TP=%d FP=%d FN=%d precision=%.3f recall=%.3f" % (
        len(poses), n_tp, n_fp, n_fn, prec, rec))
    print("[eval-annot] mean |centre err|=%.3f m  |height err|=%.3f m  |width err|=%.3f m" % (
        out["center_err_m"], out["height_err_m"], out["width_err_m"]))
    json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
