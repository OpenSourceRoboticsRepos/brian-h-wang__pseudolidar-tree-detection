# Replication image for "Detecting and Mapping Trees in Unstructured Environments
# with a Stereo Camera and Pseudo-Lidar" (Wang et al., ICRA 2021).
#
# Runs the non-learned parts of the pipeline headless, on CPU:
#   1. synthetic forest dataset in the repo's ZED output layout (map.obj, pointcloud/*.npz,
#      rgb/*.jpeg, poses.txt, calibration.yaml) -- the authors' Google Drive data is gone (404)
#   2. label_pointcloud_clusters.py  (RANSAC ground removal + DBSCAN trunk clustering on the
#      fused map; interactive "add cluster" prompt answered with 'q')
#   3. create_3d_annotations.py --load_clusters  (projects clusters into every frame, writes
#      KITTI 3D box labels)
#   4. convert_zed_data.py  (npz point clouds -> KITTI velodyne .bin + calib)
#   5. 3D Kalman-filter tracker: public AB3DMOT (Aug 2020) as a stand-in for the private
#      Agile-Track submodule, fed with noisy/dropped annotations as "detections"; results parsed
#      with the repo's tracker_visualization.tracking.TrackerResults
# PointRCNN is NOT run: no tree-detector weights were released and training is out of scope.
#
# Usage:
#   docker build --progress=plain -t osrr/brian-h-wang__pseudolidar-tree-detection:demo .
#   docker run --rm --name osrr_pltree osrr/brian-h-wang__pseudolidar-tree-detection:demo
# Output ends with "[demo] RESULT: PASS|FAIL".
FROM python:3.7-slim-bullseye

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# Debian 11 (bullseye) left the main mirrors in 2026: point apt at archive.debian.org
RUN rm -f /etc/apt/sources.list.d/* \
    && printf 'deb http://archive.debian.org/debian bullseye main\ndeb http://archive.debian.org/debian-security bullseye-security main\n' > /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update && apt-get install -y --no-install-recommends \
        git ca-certificates libgl1 libgomp1 libusb-1.0-0 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Era versions: README says Python 3.7 + Open3D 0.10/0.11; code uses np.float and yaml.load()
# open3d 0.11 still depends on the deprecated "sklearn" PyPI stub, which now refuses to install
RUN SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True pip install --no-cache-dir \
        numpy==1.21.6 open3d==0.11.2 scipy==1.7.3 pyyaml==5.4.1 \
        scikit-image==0.19.3 matplotlib==3.5.3 numba==0.56.4 filterpy==1.4.5 pillow==9.5.0 scikit-learn==1.0.2

# Public AB3DMOT (the repo's tracking/ submodule points to a private fork, Agile-Track)
RUN git clone https://github.com/xinshuoweng/AB3DMOT.git /opt/AB3DMOT \
    && cd /opt/AB3DMOT && git checkout d45e83c && rm -rf .git

COPY . /workspace/pseudolidar-tree-detection
WORKDIR /workspace/pseudolidar-tree-detection
CMD ["bash", "docker/run_demo.sh"]
