# LIO-GVM

**LIO-GVM: An Accurate, Tightly-Coupled LiDAR-Inertial Odometry with Gaussian Voxel Map**

Xingyu Ji · ShengHai Yuan · Pengyu Yin · Lihua Xie

*IEEE Robotics and Automation Letters*, vol. 9, no. 3, pp. 2200–2207, 2024

[Paper](https://arxiv.org/abs/2306.17436) · [Supplementary material](supplemental_material.pdf) · [Build](#build) · [Run a rosbag](#run-a-rosbag) · [Evaluation](#evaluation) · [Citation](#citation)

LIO-GVM estimates a sensor's motion from LiDAR scans and IMU measurements. It fits a Gaussian to each local neighborhood in a scan and stores a mean and covariance in each occupied map voxel. The estimator uses the similarity between scan and map Gaussians to select correspondences and weight the pose update.

The full source is available, including the [Gaussian voxel map](include/gvm_map.hpp), [mapping node](src/laserMapping.cpp), [sensor configurations](config), and [evaluation scripts](scripts/eval).

## Prerequisites

This ROS 1 catkin package builds the **`lio_gvm_mapping`** executable in the **`lio_gvm`** package.

The commands below assume Ubuntu with ROS Noetic Desktop Full, a C++20-capable compiler, CMake, and Git. See [CMakeLists.txt](CMakeLists.txt) for the build dependencies.

```bash
source /opt/ros/noetic/setup.bash
sudo apt update
sudo apt install build-essential cmake git libeigen3-dev libpcl-dev \
  libceres-dev libtbb-dev libgflags-dev libgoogle-glog-dev libopencv-dev \
  python3-dev python3-numpy ros-noetic-pcl-ros ros-noetic-eigen-conversions
```

- Enable OpenMP support in your compiler. The mapping code calls the OpenMP runtime directly.
- Build [livox_ros_driver](https://github.com/Livox-SDK/livox_ros_driver) and source its workspace before building this package. The preprocessor includes `livox_ros_driver/CustomMsg.h` even for Ouster data.
- [ikd-Tree](https://github.com/hku-mars/ikd-Tree) is a Git submodule. Sophus and nanoflann are included in this repository.

## Build

In a terminal with ROS and the Livox driver workspace sourced, run

```bash
rospack find livox_ros_driver
mkdir -p ~/lio_gvm_ws/src
cd ~/lio_gvm_ws/src
git clone --recurse-submodules https://github.com/Ji1Xingyu/lio_gvm.git
cd ~/lio_gvm_ws
catkin_make
source devel/setup.bash
rospack find lio_gvm
```

The last command should resolve to `~/lio_gvm_ws/src/lio_gvm`. If `include/ikd-Tree/ikd_Tree.cpp` is missing in an existing checkout, run `git submodule update --init --recursive` from the repository root and rebuild.

## Run a rosbag

The example uses [config/mcd_viral_ntu.yaml](config/mcd_viral_ntu.yaml) with an Ouster point cloud and VN100 IMU. Source `~/lio_gvm_ws/devel/setup.bash` in **each** terminal. Use a fresh ROS master so parameters from earlier runs do not carry over.

**1. Start the ROS master** in terminal 1.

```bash
roscore
```

**2. Load the configuration and start the mapping node** in terminal 2.

```bash
rosparam load "$(rospack find lio_gvm)/config/mcd_viral_ntu.yaml" /
rosrun lio_gvm lio_gvm_mapping
```

Look for `LIO-GVM mode: voxel 1 knn 20 s_t 0.7 nb 7` at startup. If it is missing, check `rosparam get /gvm/enable` and restart the node after loading the correct YAML.

**3. Inspect and play the bag** in terminal 3. Replace the example path with your recording. To evaluate the whole trajectory, start the [odometry recorder](#evaluation) before playback.

```bash
BAG=/path/to/ntu_day_02.bag
rosbag info "$BAG"
rosbag play "$BAG"
```

Check that the bag provides both input topics below. If the names differ, append remappings to the playback command, for example `/my_points:=/os_cloud_node/points /my_imu:=/vn100/imu`.

| Input topic | ROS message | What to check |
| --- | --- | --- |
| `/os_cloud_node/points` | `sensor_msgs/PointCloud2` | Ouster fields including `ring` and per-point time `t` in nanoseconds |
| `/vn100/imu` | `sensor_msgs/Imu` | Angular velocity, linear acceleration, and timestamps covering each scan |

**4. Inspect the output** in another terminal while the bag plays.

```bash
rostopic echo -n 1 /Odometry
rosrun rviz rviz -d "$(rospack find lio_gvm)/rviz_cfg/loam_livox.rviz"
```

In RViz, set the fixed frame to `camera_init` and display `/cloud_registered` as a PointCloud2. The node publishes the pose of `body` in `camera_init` on `/Odometry`. To display a trajectory, set `publish/path_en` to `true` before starting the node and add `/path` in RViz.

### Using the Ouster launch file

```bash
roslaunch lio_gvm mapping_ouster64.launch rviz:=false
```

This alternative loads [ouster64.yaml](config/ouster64.yaml) and sets `point_filter_num` to 4. To play a bag at launch, append `bag:=/absolute/path/to/recording.bag`. Omit `rviz:=false` to open RViz. For the NCD launch file, supply your own calibration with `roslaunch lio_gvm mapping_ncd128.launch config:=/absolute/path/to/ncd.yaml`.

## Configuration

Copy the closest [YAML file](config) for your sensor and load it before starting the node. Check the topics, scan line count, point timestamp units, and LiDAR-to-IMU calibration first. Both Ouster examples specify **128 scan lines**, despite the name `ouster64.yaml`.

The node subtracts `common/time_offset_lidar_to_imu` from incoming IMU timestamps when automatic synchronization is off. The MCD-VIRAL example uses `-0.1` seconds, which advances the IMU timestamps by 0.1 seconds. The Ouster launch configuration uses `0.0`. Avoid applying the same correction twice to a pre-shifted bag.

### Gaussian voxel map

The values below come from the MCD-VIRAL example. Change one setting at a time and replay the same bag to compare results.

| Parameter | Example | Effect |
| --- | --- | --- |
| `gvm/enable` | `true` | Selects LIO-GVM. Set to `false` for the point-to-plane mapping path. |
| `gvm/voxel_size` | `1.0` | Map voxel edge length in meters. |
| `gvm/knn` | `20` | Number of neighbors used to estimate each scan Gaussian. |
| `gvm/knn_max_dist` | `5.0` | Rejects a neighborhood if its farthest selected point exceeds this distance in meters. |
| `gvm/sim_thd` | `0.7` | Minimum similarity for a scan-to-map match. |
| `gvm/nb_mode` | `7` | Searches 1, 7, or 27 neighboring voxels. |
| `gvm/nb_select` | `2` | Keeps all accepted matches (0), the most similar (1), or the smallest Mahalanobis distance (2). |
| `gvm/res_stride` | `1` | Uses every nth scan Gaussian for residuals while retaining all for map updates. |
| `gvm/num_threads` | `8` | Worker count for parallel GVM operations. |

The example uses fixed extrinsics from `mapping/extrinsic_R` and `mapping/extrinsic_T`. In GVM mode, `gvm/est_extrinsic` controls online extrinsic estimation and defaults to `false`.

### Save point clouds and timing data

- Set `pcd_save/pcd_save_en` to `true` and choose a positive `pcd_save/interval` to write numbered batches under [PCD](PCD). With `-1`, the node buffers the full run in memory and writes `PCD/scans.pcd` on normal shutdown. Use batches for long recordings.
- Set the top-level `timing_log` parameter to `true` to write per-frame timings, map size, and memory statistics to `timing.csv` in the node's working directory. Move the file before the next run to keep it.

## Evaluation

Before playing the bag, start the recorder in a separate terminal. It writes `/Odometry` to a TUM trajectory with columns `timestamp x y z qx qy qz qw`.

```bash
mkdir -p ~/lio_gvm_results
cd ~/lio_gvm_results
python3 "$(rospack find lio_gvm)/scripts/eval/odom2tum.py" odom.tum
```

After playback, stop the recorder with Ctrl+C. In the same directory, convert a ground-truth CSV with headers `t,x,y,z,qx,qy,qz,qw` and timestamps in seconds. Skip the first Python command if you already have `gt.tum`.

```bash
EVAL="$(rospack find lio_gvm)/scripts/eval"
python3 "$EVAL/gt2tum.py" /path/to/ground_truth.csv gt.tum
python3 "$EVAL/ape.py" gt.tum odom.tum
python3 "$EVAL/kitti_eval.py" gt.tum odom.tum
```

| Script | Output |
| --- | --- |
| [ape.py](scripts/eval/ape.py) | Position RMSE after rigid alignment over the full trajectory, plus 20-second error windows after initial alignment. |
| [kitti_eval.py](scripts/eval/kitti_eval.py) | Segment translation error (%) and rotation error (degrees per 10 m), plus errors after aligning the first matched pose. |

Both scripts match poses less than 60 ms apart. A third positional argument adds a time offset in seconds to the estimated timestamps. The KITTI-style script skips the first 3 seconds of ground truth by default. Pass a fourth argument to change that duration. Short trajectories may have no segments long enough for the 100–800 m report.

**Sanity check.** To test the evaluator with a trajectory against itself, run `python3 "$EVAL/kitti_eval.py" gt.tum gt.tum 0 0`. The two zeros disable the timestamp offset and the initial skip. With the default skip, a pose just before the cutoff can match the first retained ground-truth pose and shift the origin alignment.

## Citation

If you use LIO-GVM in your research, please cite the paper.

```bibtex
@article{ji2024liogvm,
  title   = {{LIO-GVM}: An Accurate, Tightly-Coupled {LiDAR}-Inertial Odometry with Gaussian Voxel Map},
  author  = {Ji, Xingyu and Yuan, ShengHai and Yin, Pengyu and Xie, Lihua},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2024},
  volume  = {9},
  number  = {3},
  pages   = {2200--2207}
}
```

## Acknowledgments

We thank the authors of [the direct LiDAR-inertial odometry method by Xu et al.](https://arxiv.org/abs/2107.06829), [ikd-Tree](https://github.com/hku-mars/ikd-Tree), and [VGICP](https://github.com/SMRT-AIST/fast_gicp) for their work on LiDAR-inertial estimation, incremental mapping, and point cloud registration.
