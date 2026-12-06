---
venue: ICRA
year: 2021
repo: brian-h-wang__pseudolidar-tree-detection
url: https://github.com/brian-h-wang/pseudolidar-tree-detection
commit: 299abd3
paper: Detecting and Mapping Trees in Unstructured Environments with a Stereo Camera and Pseudo-Lidar
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/make_synthetic_forest.py, docker/evaluate_annotations.py, docker/run_tracker.py
base_image: python:3.7-slim-bullseye
gpu_required: "no"
data: "synthetic (ZED-layout forest: 24 trunks, 100 frames, ~60 MB generated in-container; authors' Google Drive folder is 404)"
demo: synthetic forest -> label_pointcloud_clusters.py (RANSAC+DBSCAN) -> create_3d_annotations.py (KITTI 3D boxes, scored vs GT) -> convert_zed_data.py -> public AB3DMOT Kalman tracker on noisy simulated detections, parsed with the repo's TrackerResults
run_command: docker build --progress=plain -t osrr/brian-h-wang__pseudolidar-tree-detection:demo . && docker run --rm --name osrr_pltree osrr/brian-h-wang__pseudolidar-tree-detection:demo
result: partial
result_detail: "synthetic forest: 24/24 trunks auto-clustered, 1896 boxes over 100 frames P=R=1.000 (centre err 0.005 m); AB3DMOT stand-in tracked 23/23 trees in range, error 0.102->0.084 m; RESULT: PASS. No real data (Drive 404), tracker submodule private, no PointRCNN tree weights"
fixes: bullseye apt -> archive.debian.org; SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL for open3d 0.11 'sklearn' dep + scikit-learn for open3d.ml import; pinned numpy 1.21/PyYAML 5.4 (np.float, yaml.load); synthetic map.obj needs faces (Open3D drops unreferenced vertices); 'q' piped to interactive labeller; private Agile-Track submodule replaced by public AB3DMOT d45e83c
image_size: 1.47 GB
build_minutes: 3
work_minutes: 40
date: "2026-12-05"
---

## Summary

Mixed repo: semi-automatic 3D labelling of tree trunks from ZED stereo "pseudo-lidar" (non-learned), PointRCNN training on the labels (learned), and an AB3DMOT-style 3D Kalman-filter tracker. Following the scope notes, only the non-learned parts were replicated. The real data is unavailable: the authors' Google Drive folder returns 404, and raw SVO would need the proprietary ZED SDK anyway. The `tracking` submodule (brian-h-wang/Agile-Track) is private or deleted. The PointRCNN fork is public but has no tree-detector weights; its README only links the original KITTI Car model. So the demo uses a synthetic forest written in exactly the layout that `process_svo_files.py` produces. The repo's labelling and annotation scripts run on it unmodified, and the public AB3DMOT (which Agile-Track forked) runs on simulated noisy detections. Everything runs headless on CPU in about 30 s and ends with `[demo] RESULT: PASS`. The result is `partial` because it uses synthetic data and a stand-in tracker, and no detector was run.

## Repository

- Python 3.7, Open3D 0.10/0.11, numpy, scipy, PyYAML; ZED SDK only for `process_svo_files.py`.
- `pointcloud_annotation/`: `TreePointCloud` (RANSAC ground removal, DBSCAN trunk clustering), `Dataset`/`ZedDataset` (pose transforms, KITTI label writing), `Labeller` (auto clusters + interactive add with the Open3D point picker).
- `convert_zed_data.py`: ZED npz to KITTI velodyne/calib/image.
- `tracker_visualization/`: parses KITTI-tracking-format results (`TrackerResults.load`) and visualizes them in Open3D. `visualization.py` imports a non-existent `tracker_vis` package.
- Submodules (SSH URLs, not checked out): `PointRCNN` (public over https, commit 444cd32 "Train on ZED data") and `tracking` = Agile-Track (https clone: "Repository not found").

## Steps

1. Read README and code. The submodules are empty. Cloned PointRCNN over https: no tree checkpoint. The Agile-Track clone failed with `remote: Repository not found.` The Google Drive folder `10wYXolnH8tY95gJmOjIu8k3oubIv6AS3` returns HTTP 404. Decided on a synthetic forest dataset and the public AB3DMOT (xinshuoweng/AB3DMOT @ d45e83c, Aug 2020) as the tracker.
2. Dockerfile on `python:3.7-slim-bullseye`. Fixes needed:
   - `apt-get install` gave `404 Not Found` on deb.debian.org bullseye-security. Pointed sources at archive.debian.org.
   - `pip install open3d==0.11.2` pulls the deprecated `sklearn` stub, which now refuses to install. Set `SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True`.
   - `import open3d` then failed with `No module named 'sklearn'` (open3d.ml imports it). Added `scikit-learn==1.0.2`.
   - Pinned numpy 1.21.6 and PyYAML 5.4.1, because the code uses `np.float` and `yaml.load()` without a Loader.
3. `docker/make_synthetic_forest.py` writes `map.obj`, `pointcloud/N.npz` (camera frame, 15 m range, ±55° FOV, range-dependent noise), `rgb/N.jpeg`, `poses.txt` (gently weaving 10 m path, 0.1 m/frame), `calibration.yaml` and `gt_trees.txt`. The scene has 24 cylindrical trunks (r 0.1-0.25 m, h 4-6 m), a bumpy ground plane and small bush clutter. First attempt: `Unable to load file map.obj with ASSIMP`, an empty mesh. Open3D's obj reader drops vertices that are not in a face, so the generator now adds dummy triangles (the ZED export is a mesh too).
4. `label_pointcloud_clusters.py` with `q` piped to the interactive add-cluster prompt: 24 correct clusters, 0 incorrect, bushes rejected by `min_cluster_size`. `create_3d_annotations.py --load_clusters` wrote 100 label files with 1896 boxes. `docker/evaluate_annotations.py` scores them against the GT, transformed with the repo's own `Pose`/`transform_points`.
5. `convert_zed_data.py --skip_images` produced 100 velodyne `.bin` and 100 calib files.
6. `docker/run_tracker.py` turns the labels into detections: within 12 m, position noise σ 0.08 m, size jitter ±10%, 15% misses, Poisson(0.3) false positives per frame. It runs `AB3DMOT(max_age=3, min_hits=3)`, writes results in AB3DMOT's KITTI tracking format, and reads them back with the repo's `TrackerResults.load`. Tracks are scored against the GT trees. Numba object-mode warnings from AB3DMOT are silenced.

## Result

```
[demo] 2/5 label_pointcloud_clusters.py ...
Saved 24 clusters to file /tmp/pltree/data/training/SynthForest1/clusters.npz
Correct auto-generated clusters: 24
Incorrect auto-generated clusters: 0
User-added clusters: 0
[demo] 3/5 create_3d_annotations.py --load_clusters (per-frame KITTI 3D boxes)
[demo] labels written: 100 frames, 1896 boxes
[eval-annot] frames=100 boxes TP=1896 FP=0 FN=0 precision=1.000 recall=1.000
[eval-annot] mean |centre err|=0.005 m  |height err|=0.037 m  |width err|=0.065 m
[demo] 4/5 convert_zed_data.py (npz -> KITTI velodyne .bin + calib)
[demo] velodyne files: 100, calib files: 100
[demo] 5/5 AB3DMOT 3D Kalman-filter tracker on simulated noisy detections
[tracker] frames=100 detections=1142 (simulated FPs 30) -> 38 tracks written to /tmp/pltree/tracker_results.txt
[tracker] trees in range=23 tracked=23  extra fragments=13  false tracks=2
[tracker] mean position error: detections 0.102 m -> tracks 0.084 m
[demo] check annotation precision >= 0.95               ok
...
[demo] check track error < detection error              ok
[demo] RESULT: PASS
```

## How to reproduce

```
git clone --recurse-submodules -b osrr-replication https://github.com/OpenSourceRoboticsRepos/brian-h-wang__pseudolidar-tree-detection.git
cd brian-h-wang__pseudolidar-tree-detection
docker build --progress=plain -t osrr/brian-h-wang__pseudolidar-tree-detection:demo .
docker run --rm --name osrr_pltree osrr/brian-h-wang__pseudolidar-tree-detection:demo
```

Build log: `/data/ecervera/replication_scratch/brian-h-wang__pseudolidar-tree-detection/build.log`. Run log: `.../run.log`.

## Limitations / notes

- Synthetic data only: the authors' Drive folder is 404, and SVO processing needs the ZED SDK (not containerized). The clean synthetic cylinders make the labelling look perfect; real stereo clouds with canopy and undergrowth are much harder.
- The tracker is the public AB3DMOT, not the authors' private Agile-Track fork. Its detections are simulated from labels, not PointRCNN output. With 3D-IoU association on thin trunk boxes, some tracks fragment (13 extra fragments across 23 trees). Run-to-run counts vary slightly because Open3D's RANSAC is not seeded.
- PointRCNN was not built or run: no tree weights were released and training is out of scope. The fork's KITTI Car model would not test the paper's method. GPU not needed; this is a CPU-only path.
- `visualize_tracking.py` (Open3D GUI, broken `tracker_vis` import) and the interactive cluster-adding GUI were not exercised.
- The box range filter in `Dataset.write_kitti_annotations` uses `hypot(x, y)`, i.e. lateral and vertical distance, so trees far ahead are still labelled. The evaluation mirrors this.
