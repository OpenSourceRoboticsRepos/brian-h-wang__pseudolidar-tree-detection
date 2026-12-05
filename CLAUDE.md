# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Code for "Detecting and Mapping Trees in Unstructured Environments with a Stereo Camera and Pseudo-Lidar" (Wang et al., ICRA 2021). The pipeline is:

1. **ZED SVO processing** (`process_svo_files.py`, `zed_svo_processing/`): needs the proprietary ZED SDK + pyzed. Writes, per recording, `pointcloud/N.npz` (sparse stereo cloud, camera frame, keys `points`, `colors`), `rgb/N.jpeg`, `map.obj` (fused global map), `poses.txt` (`t x y z qx qy qz qw`), `calibration.yaml`.
2. **Semi-automatic 3D labelling** (`pointcloud_annotation/`):
   - `label_pointcloud_clusters.py --data_path data/training`: for each dataset dir, RANSAC ground removal + DBSCAN on `map.obj` (`Labeller.auto_cluster`), auto-keeps every cluster (the review prompt is commented out), then asks interactively whether to add clusters (`a`/`v`/`u`/`q`, Open3D picker window). Writes `clusters.npz` + `clustering_stats.txt`.
   - `create_3d_annotations.py --data_path ... --output_path ... --load_clusters`: transforms each cluster into every frame (pose), fits an axis-aligned box extended to the full-cloud vertical extrema, writes KITTI label files `label_2/%06d.txt` (class `Car` as placeholder, ry = 0).
3. **KITTI conversion** (`convert_zed_data.py`): npz -> `velodyne/*.bin`, `calib/*.txt`, `image_2/*.png`.
4. **Detector**: `PointRCNN` submodule (brian-h-wang/PointRCNN fork, public). No tree weights released.
5. **Tracker**: `tracking` submodule = brian-h-wang/Agile-Track (private / not found), an AB3DMOT fork. `tracker_visualization/` parses tracker output (`TrackerResults.load`, KITTI tracking format) and visualizes it with Open3D (needs a display; its `visualization.py` imports a `tracker_vis` module that does not exist).

Coordinates: world/local clouds use ZED ROS-style x forward, y left, z up; labels are KITTI camera frame (x right, y down, z forward). `Pose.world_to_local_transform()` in `pointcloud_annotation/dataset.py`.

Gotchas: `MultiDataset` treats every subdirectory of `--data_path` as a dataset (a `kitti_object` dir inside it just triggers a warning). The box range filter uses `hypot(x, y)` (lateral and vertical), not forward distance. Open3D's `.obj` reader drops vertices not referenced by a face. Code relies on `np.float` and `yaml.load()` without Loader (old numpy / PyYAML < 6).

## Docker (replication)

Files: `Dockerfile`, `.dockerignore`, `docker/run_demo.sh`, `docker/make_synthetic_forest.py`, `docker/evaluate_annotations.py`, `docker/run_tracker.py`.

```
docker build --progress=plain -t osrr/brian-h-wang__pseudolidar-tree-detection:demo .
docker run --rm --name osrr_pltree osrr/brian-h-wang__pseudolidar-tree-detection:demo
```

Base `python:3.7-slim-bullseye` (apt via archive.debian.org), Open3D 0.11.2, numpy 1.21. CPU only, ~30 s. The demo generates a synthetic forest in the ZED output layout (the authors' Google Drive data returns 404), runs steps 2 and 3 for real, scores the labels against ground truth, then runs the public AB3DMOT (`/opt/AB3DMOT`, commit d45e83c) on noisy/dropped labels as simulated detections and reads the result back with `TrackerResults.load`. Ends with `[demo] RESULT: PASS|FAIL`. PointRCNN is not built or run (no released tree weights; training is out of scope).
