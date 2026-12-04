# RL navigation with U-Net + LiDAR (AirSim)

Koda Adam's part of the project. A drone learns to fly to a goal and avoid obstacles in the IIIT Sri City AirSim campus, using reinforcement learning (RecurrentPPO, plus TRPO for comparison). Its observations are a 5×5 obstacle grid from a U-Net segmentation of the camera image, 7 LiDAR range sectors, the goal direction, and its own velocity. **All results are from simulation.**

## Files

| File / folder | What it does |
| --- | --- |
| `airsim_env.py` | Gymnasium environment wrapping the AirSim multirotor |
| `config.py` | All settings: sensors, action limits, rewards, training |
| `reward.py` | Step reward (time, goal progress, collision, LiDAR closeness, smoothness) |
| `unet.py`, `occupancy.py` | U-Net obstacle segmentation and pooling to the 5×5 grid |
| `lidar.py` | LiDAR point cloud to sector ranges |
| `train_ppo.py`, `train_trpo.py` | Training scripts |
| `test.py` | Evaluation: rollouts, smoothing-alpha sweep, PPO vs TRPO |
| `callbacks.py` | Episode CSV logging and success-rate checkpoints |
| `live_view.py` | Debug window for the occupancy grid |
| `drone-location.py` | Manual keyboard flight to read NED coordinates |
| `settings.json` | AirSim settings used (camera + 16-channel LiDAR) |
| `UNET-MODEL/` | U-Net training/testing and the AirSim data-collection tools (see its own README) |
| `weights/unet.pt` | Trained U-Net weights |
| `models/` | Trained policies: only the `best` / `final` file of each run is kept here |
| `logs/` | TensorBoard logs and episode / success-rate CSVs per run |

## Setup and run

Copy `settings.json` into your AirSim settings folder, start the campus environment and press Play. Then, from this folder:

```bash
pip install -r requirements.txt

python train_ppo.py --timesteps 300000 --alpha 0.05
python test.py --mode rollout --model models/latest-real-rl/best/ppo_uav_best_alpha0.05.zip --episodes 5
python test.py --mode compare     # PPO vs TRPO
```

## U-Net results

From `UNET-MODEL/unet_evaluation/metrics.json` (108 held-out AirSim validation images): accuracy 0.945, precision 0.859, recall 0.827, mean IoU 0.832. Plots are in the same folder.

## Not in this folder

- The U-Net image datasets (`UNET-MODEL/data`, `UNET-MODEL/data_val`, about 2,000 images / 82 MB) and the intermediate `*_steps.zip` checkpoints. They are still in the `reinforcement-learning` branch. Regenerate the data with `UNET-MODEL/env_data_collection/`, or put a copy on Drive and link it here.

Licence: MIT (see `LICENSE`), © Koda Adam.
