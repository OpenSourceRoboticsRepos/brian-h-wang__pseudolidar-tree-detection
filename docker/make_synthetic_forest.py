#!/usr/bin/env python3
"""
Generate a synthetic forest dataset in the layout that process_svo_files.py (ZED SDK) produces:

  <out>/<name>/map.obj           fused global point cloud (vertices + vertex colors)
  <out>/<name>/pointcloud/N.npz  per-frame sparse stereo ("pseudo-lidar") cloud, camera frame
  <out>/<name>/rgb/N.jpeg        per-frame image (placeholder; only file names are used)
  <out>/<name>/poses.txt         timestamp x y z qx qy qz qw (world frame)
  <out>/<name>/calibration.yaml  image_width/height, fx, fy, cx, cy
  <out>/<name>/gt_trees.txt      ground truth: x y radius height (world frame)

Frames follow the ZED ROS-style convention the repo assumes: x forward, y left, z up.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image


def sample_trunk(rng, cx, cy, r, h, spacing):
    n_theta = max(int(2 * np.pi * r / spacing), 12)
    n_z = int(h / spacing)
    th, z = np.meshgrid(np.linspace(0, 2 * np.pi, n_theta, endpoint=False), np.linspace(0, h, n_z))
    th = th.ravel() + rng.normal(0, 0.02, th.size)
    z = z.ravel()
    rr = r + rng.normal(0, 0.01, th.size)
    pts = np.stack([cx + rr * np.cos(th), cy + rr * np.sin(th), z], 1)
    col = np.tile([110, 80, 50], (len(pts), 1)) + rng.integers(-15, 15, (len(pts), 3))
    return pts, col


def make_scene(rng, n_trees, length, half_width, spacing):
    # Ground: slightly bumpy plane
    gx, gy = np.meshgrid(np.arange(-5, length + 15, spacing * 4), np.arange(-half_width, half_width, spacing * 4))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 0.03 * np.sin(gx * 0.7) + 0.03 * np.cos(gy * 0.9) + rng.normal(0, 0.01, gx.size)
    pts = [np.stack([gx, gy, gz], 1)]
    cols = [np.tile([70, 110, 50], (gx.size, 1)) + rng.integers(-20, 20, (gx.size, 3))]

    trees = []
    while len(trees) < n_trees:
        x = rng.uniform(1.0, length + 12)
        y = rng.uniform(-half_width + 1, half_width - 1)
        if abs(y) < 1.5:  # keep the robot's path clear
            continue
        if any(np.hypot(x - t[0], y - t[1]) < 2.0 for t in trees):
            continue
        trees.append((x, y, rng.uniform(0.1, 0.25), rng.uniform(4.0, 6.0)))
    for (x, y, r, h) in trees:
        p, c = sample_trunk(rng, x, y, r, h, spacing)
        pts.append(p)
        cols.append(c)

    # Clutter: small bushes / debris, smaller than min_cluster_size
    for _ in range(15):
        x, y = rng.uniform(0, length + 12), rng.uniform(-half_width, half_width)
        if abs(y) < 1.5:
            continue
        p = np.stack([x + rng.normal(0, 0.12, 120), y + rng.normal(0, 0.12, 120), np.abs(rng.normal(0.9, 0.15, 120))], 1)
        pts.append(p)
        cols.append(np.tile([40, 140, 40], (120, 1)))
    return np.concatenate(pts), np.clip(np.concatenate(cols), 0, 255).astype(np.uint8), np.array(trees)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/training")
    ap.add_argument("--name", default="SynthForest1")
    ap.add_argument("--n_trees", type=int, default=24)
    ap.add_argument("--n_frames", type=int, default=100)
    ap.add_argument("--step", type=float, default=0.1, help="metres travelled per frame")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    root = Path(args.out) / args.name
    (root / "pointcloud").mkdir(parents=True, exist_ok=True)
    (root / "rgb").mkdir(parents=True, exist_ok=True)

    length = args.n_frames * args.step
    pts, cols, trees = make_scene(rng, args.n_trees, length, 8.0, 0.025)
    np.savetxt(root / "gt_trees.txt", trees, fmt="%.4f", header="x y radius height (world frame)")

    # Fused map as a ZED-style .obj (vertices with colors; slightly noisier than truth)
    # Open3D's .obj reader drops vertices not referenced by a face, so like the ZED mesh export
    # every vertex belongs to a (dummy) triangle.
    n3 = (len(pts) // 3) * 3
    map_pts = pts[:n3] + rng.normal(0, 0.005, (n3, 3))
    with open(root / "map.obj", "w") as f:
        for p, c in zip(map_pts, cols[:n3] / 255.0):
            f.write("v %.4f %.4f %.4f %.3f %.3f %.3f\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))
        for k in range(0, n3, 3):
            f.write("f %d %d %d\n" % (k + 1, k + 2, k + 3))

    with open(root / "calibration.yaml", "w") as f:
        f.write("image_width: 1280\nimage_height: 720\nfx: 700.0\nfy: 700.0\ncx: 640.0\ncy: 360.0\n")

    img = Image.fromarray(np.full((72, 128, 3), 90, np.uint8))
    poses = []
    cam_h = 0.6
    for i in range(args.n_frames):
        x = i * args.step
        y = 0.4 * np.sin(x / 3.0)
        yaw = np.arctan2(0.4 / 3.0 * np.cos(x / 3.0), 1.0)
        q = Rotation.from_euler("z", yaw).as_quat()  # scalar-last
        pos = np.array([x, y, cam_h])
        poses.append([i / 12.0, *pos, *q])

        # Local cloud: world -> camera frame, keep 15 m range and +-55 deg FOV, stereo-like noise
        R = Rotation.from_quat(q).as_matrix()
        loc = (pts - pos) @ R
        rng_ = np.linalg.norm(loc[:, :2], axis=1)
        keep = (loc[:, 0] > 0.3) & (rng_ < 15.0) & (np.abs(np.arctan2(loc[:, 1], loc[:, 0])) < np.radians(55))
        idx = np.flatnonzero(keep)
        idx = rng.choice(idx, size=min(len(idx), 40000), replace=False)
        lp = loc[idx] + rng.normal(0, 1, (len(idx), 3)) * (0.005 + 0.002 * rng_[idx, None])
        np.savez_compressed(root / "pointcloud" / ("%d.npz" % i), points=lp.astype(np.float32), colors=cols[idx])
        img.save(root / "rgb" / ("%d.jpeg" % i))
    np.savetxt(root / "poses.txt", np.array(poses), fmt="%.6f")
    print("[synth] wrote %s: %d map points, %d trees, %d frames" % (root, len(pts), len(trees), args.n_frames))


if __name__ == "__main__":
    main()
