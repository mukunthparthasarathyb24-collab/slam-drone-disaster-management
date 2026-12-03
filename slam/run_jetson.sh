#!/bin/bash
# Jetson pipeline benchmark - run from this folder:  bash run_jetson.sh
cd "$(dirname "$0")"
echo "===== board ====="
cat /proc/device-tree/model 2>/dev/null; echo
cat /etc/nv_tegra_release 2>/dev/null
python3 --version; free -h | head -n 2
nvpmodel -q 2>/dev/null || sudo nvpmodel -q 2>/dev/null
echo "===== packages ====="
python3 -c "import numpy, scipy, cv2; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'opencv', cv2.__version__)" \
  || { echo "MISSING: run  sudo apt install -y python3-numpy python3-scipy python3-opencv"; exit 1; }
echo "===== 1/2: SLAM + camera + FL (CPU) on a real AirSim map ====="
python3 jetson_bench.py --run runs/airsim_run --skip yolo
if python3 -c "import ultralytics, torch" 2>/dev/null; then
  echo "===== 2/2: YOLO (your self-labelled obstacle model) ====="
  python3 jetson_bench.py --skip slam,camera --yolo obstacle_yolo_best.pt \
      --image runs/airsim_run/frames/frame_000040.png --yolo-train datasets/obstacles_v1
else
  echo "===== 2/2 skipped: ultralytics/torch not installed (see README_JETSON.txt step 4) ====="
fi
echo "Done. Send the report.txt files from the bench_* folders."
