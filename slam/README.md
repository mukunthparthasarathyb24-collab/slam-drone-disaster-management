# GPS-free SLAM, exploration and mapping (AirSim)

The drone localises itself with IMU + barometer + 360° LiDAR (no GPS, no simulator position), explores the IIIT Sri City campus model on its own, and builds 3D maps. This folder also holds the offline tools: map cleaning, multi-flight merging, self-labelled obstacle data, federated learning, and the Jetson Nano benchmark.

This is the version installed on the simulation laptop (as of 30 Nov 2026; checked file by file against the laptop on 3 Dec). `jetson_bench.py` is the newer copy from the Jetson kit that produced the Nano timings. **All flight results are from simulation.** The only hardware results are the Jetson Nano timings.

## Files

| File | What it does |
| --- | --- |
| `slam_core.py` | Estimator: Mahony attitude filter, 9-state Kalman filter (position, velocity, accel bias), 4-DOF point-to-plane ICP with degeneracy check and Mahalanobis gate, 0.2 m voxel map, pose graph + loop closure, lost-track recovery, command-velocity clamp. numpy + scipy only. |
| `explore.py` | Autonomous exploration: 2D occupancy grid, frontiers, Dijkstra path planning, heading choice, backtracking along the known path when lost. |
| `camera.py` | RGB + depth capture (tries every `simGetImages` call style), dense camera map, PLY export (x forward, y left, z up). |
| `autonomous_slam.py` | Main flight program: connects to AirSim, flies on its own estimate, logs, saves maps and frames. |
| `test_synthetic.py` | Closed-loop test without AirSim (toy world, simulated sensors). Checks the logic only. |
| `clean_maps.py` | Voxel + statistical-outlier cleaning, writes small binary PLYs for CloudCompare. |
| `merge_runs.py` | Merges several flights into one map, keeping only the trusted part of each flight. |
| `autolabel.py` | Turns saved camera + depth frames into YOLO obstacle labels (no hand labelling). |
| `fl_yolo.py` | Federated YOLO across simulated clients (FedAvg vs weighted). |
| `uav_fl.py` | Drone-tour federated learning with synthetic IoT hazard data and a simple radio model. |
| `jetson_bench.py`, `run_jetson.sh` | Times every part on the Jetson Nano. |
| `airsim_settings.example.json` | Copy of the simulation laptop's AirSim `settings.json` (360° 16-channel LiDAR ±20°, 100 m; 256×256 RGB + depth camera; IMU; barometer). |

All scripts import each other from this folder, so run them from here.

## Rule

The simulator's true position is logged only to score a flight afterwards. It is never used to fly or to cut/merge maps.

## Setup

1. Start the campus environment (see `../Custom-Environment.md`) and press Play. Put the LiDAR, camera, IMU and barometer from `airsim_settings.example.json` into your AirSim `settings.json`.
2. In WSL (or any Python 3.8+):

```bash
pip install -r requirements.txt     # only the first block is needed for SLAM
```

## Run

```bash
# Autonomous exploration flight (12 m clears the 7.6 m entrance wall; 8 m does not)
python3 autonomous_slam.py --explore --alt 12 --radius 120 --budget 600
# add --save-frames 0.5 to save a camera + depth frame every 0.5 s (for autolabel)

# Clean one flight's maps for CloudCompare
python3 clean_maps.py runs/<flight folder>

# Merge every flight in runs/ into one map -> runs/merged_<time>/
python3 merge_runs.py --all

# Self-labelled obstacle dataset from saved frames, then federated YOLO
python3 autolabel.py runs/<flight folder>
python3 fl_yolo.py datasets/obstacles_v1 --compare

# Drone-tour federated learning (synthetic data)
python3 uav_fl.py --fault systematic --quality local

# Logic test without AirSim
python3 test_synthetic.py --explore

# On the Jetson Nano (copy this folder + one recorded run first)
bash run_jetson.sh
```

Flight outputs go to `runs/<date_time>/` (trajectory, maps, PLYs, summary). They are git-ignored: keep them on Drive.

## Results so far

| What | Result | Where measured |
| --- | --- | --- |
| Best single flight | 116.9 m flown, 2.52 m RMS position error, lost 26% of the time | AirSim |
| 11 exploration flights | 38–136 m, RMS error 0.77–9.01 m, lost 18–50% | AirSim |
| Merged map | 10 flights, ~80 × 86 m, worst error in kept parts ≤ 1.4 m | AirSim |
| Self-labelled YOLOv8n | mAP50 0.616, precision 0.772, recall 0.554 (88 frames) | AirSim images, RTX 4060 |
| Weighted FL vs FedAvg | 0.943 vs 0.928 accuracy with systematic label faults | Synthetic data |
| SLAM loop on Jetson Nano | ~415% of one CPU core (too slow as is); scan matching p95 268 ms | Jetson Nano (CPU) |
| U-Net segmentation | 155 ms median per frame | Jetson Nano (GPU, FP32) |

## Known limits

- Localisation still loses track for 18–50% of each flight; no loop closures have fired in exploration flights yet.
- The SLAM loop is about 4× too slow for one Nano core. A speed-up branch (point cap, coarser submap) made ICP ~4× faster on a desktop CPU but made exploration accuracy worse in synthetic tests, so it is **not** in this version.
- Federated learning uses synthetic sensor data; the radio model is a simple path-loss model (~46 m range), not a measurement.
