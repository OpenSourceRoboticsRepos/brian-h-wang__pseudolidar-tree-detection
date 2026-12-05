#!/usr/bin/env bash
# Headless demo of the non-learned pseudo-lidar tree pipeline on a synthetic forest.
# Usage (inside the image): bash docker/run_demo.sh [work_dir]
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:-/tmp/pltree}
DATA=$WORK/data/training
KITTI=$WORK/data/kitti_object/training
cd "$REPO"
rm -rf "$WORK" && mkdir -p "$WORK"

echo "[demo] 1/5 generating synthetic ZED-style forest dataset"
python docker/make_synthetic_forest.py --out "$DATA"

echo "[demo] 2/5 label_pointcloud_clusters.py (auto ground removal + DBSCAN; 'q' answers the add-cluster prompt)"
echo q | python label_pointcloud_clusters.py --data_path "$DATA" | grep -v "Keeping cluster\|Review highlighted" | tail -n 12
cat "$DATA"/SynthForest1/clustering_stats.txt

echo "[demo] 3/5 create_3d_annotations.py --load_clusters (per-frame KITTI 3D boxes)"
python create_3d_annotations.py --data_path "$DATA" --output_path "$KITTI" --load_clusters | grep -v "^Writing labels" || true
echo "[demo] labels written: $(ls "$KITTI"/label_2 | wc -l) frames, $(cat "$KITTI"/label_2/*.txt | wc -l) boxes"
python docker/evaluate_annotations.py --dataset "$DATA/SynthForest1" --labels "$KITTI/label_2" --json "$WORK/annot.json"

echo "[demo] 4/5 convert_zed_data.py (npz -> KITTI velodyne .bin + calib)"
python convert_zed_data.py --data_path "$DATA" --output_path "$KITTI" --skip_images | tail -n 1
echo "[demo] velodyne files: $(ls "$KITTI"/velodyne | wc -l), calib files: $(ls "$KITTI"/calib | wc -l)"

echo "[demo] 5/5 AB3DMOT 3D Kalman-filter tracker on simulated noisy detections"
python docker/run_tracker.py --dataset "$DATA/SynthForest1" --labels "$KITTI/label_2" \
    --out "$WORK/tracker_results.txt" --json "$WORK/track.json"

python - "$WORK" "$KITTI" <<'EOF'
import json, sys, os
w, k = sys.argv[1], sys.argv[2]
a = json.load(open(w + "/annot.json")); t = json.load(open(w + "/track.json"))
n_vel = len(os.listdir(k + "/velodyne"))
checks = {
    "annotation precision >= 0.95": a["precision"] >= 0.95,
    "annotation recall >= 0.95": a["recall"] >= 0.95,
    "box centre error < 0.10 m": a["center_err_m"] < 0.10,
    "KITTI velodyne files == frames": n_vel == a["frames"],
    "tracker covers >= 90% of trees in range": t["trees_tracked"] >= 0.9 * t["trees_in_range"],
    "tracker false tracks <= 2": t["false_tracks"] <= 2,
    "track error < detection error": t["trk_err_m"] < t["det_err_m"],
}
for name, ok in checks.items():
    print("[demo] check %-42s %s" % (name, "ok" if ok else "FAILED"))
print("[demo] RESULT: %s" % ("PASS" if all(checks.values()) else "FAIL"))
sys.exit(0 if all(checks.values()) else 1)
EOF
