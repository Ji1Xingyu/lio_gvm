//
// Created by xingyu on 22/12/22.
//
#include <vector>
#include <cmath>
#include <filesystem>
#include <algorithm>
#include <unordered_map>
#include <shared_mutex>

#include <queue>
#include <deque>
#include <iostream>
#include <fstream>
#include <ctime>
#include <cfloat>
#include <iterator>
#include <sstream>
#include <iomanip>
#include <string>
#include <limits>
#include <iomanip>
#include <array>
#include <thread>
#include <random>
#include <mutex>
#include <boost/circular_buffer.hpp>

#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver/CustomMsg.h>
#include <ikd-Tree/ikd_Tree.h>

#include "../src/preprocess.h"
#include "../src/IMU_Processing.hpp"
#include "../src/voxelProcess.hpp"


#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver/CustomMsg.h>
#include <ikd-Tree/ikd_Tree.h>
#include "fast_vgicp/fast_vgicp.hpp"


#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <rosbag/message_instance.h>


#include <std_msgs/Header.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <boost/foreach.hpp>
#include <boost/filesystem.hpp>
#include <rosbag/message_instance.h>

std::vector<double> vecShape;
std::vector<double> vecRes;

std::vector<double> vecGrndShape;

std::deque<int> idx_buffer;
std::deque<sensor_msgs::PointCloud2::ConstPtr> lidar_msg_buffer;
std::deque<geometry_msgs::PoseStamped::ConstPtr> pose_msg_buffer;


std::shared_mutex pose_tx;

std::unordered_map<double, Eigen::Matrix4d, std::hash<double>, std::equal_to<double>,
        Eigen::aligned_allocator<std::pair<const double, Eigen::Matrix4d>>> my_map;

void standard_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg)
{
    lidar_msg_buffer.push_back(msg);
}

void pose_cbk(const geometry_msgs::PoseStamped::ConstPtr &msg){
    pose_tx.lock();
    pose_msg_buffer.push_back(msg);
    pose_tx.unlock();
}

int findClosestIndex(double d, const std::vector<std::pair<double, int>>& v) {
    if (v.empty()) {
        return -1;  // return -1 if the vector is empty
    }
    double minDiff = std::abs(d - v[0].first);
    int closestIndex = v[0].second;
    for (size_t i = 1; i < v.size(); i++) {
        double diff = std::abs(d - v[i].first);
        if (diff < minDiff) {
            minDiff = diff;
            closestIndex = v[i].second;
        }
    }
    return closestIndex;
}

void coordShift() {
//    geometry_msgs::PoseStamped pTmp;
//    pTmp.header.stamp = ros::Time().fromSec(lidar_end_time);
//    pTmp.header.frame_id = "orign_pose";
//
//    Eigen::Matrix4d mapped2L0 = Eigen::Matrix4d::Identity();
//    mapped2L0.block<3, 1>(0, 3) = state_point.pos;
//    mapped2L0.block<3, 3>(0, 0) = state_point.rot.toRotationMatrix();
//    mapped2L0 = v2L.inverse() * mapped2L0 * v2L;
//    Eigen::Quaterniond qd(mapped2L0.block<3, 3>(0, 0));
//    pTmp.pose.position.x = mapped2L0.block<3, 1>(0, 3).x();
//    pTmp.pose.position.y = mapped2L0.block<3, 1>(0, 3).y();
//    pTmp.pose.position.z = mapped2L0.block<3, 1>(0, 3).z();
//    pTmp.pose.orientation.x = qd.x();
//    pTmp.pose.orientation.y = qd.y();
//    pTmp.pose.orientation.z = qd.z();
//    pTmp.pose.orientation.w = qd.w();
//    vecPose.push_back(pTmp);

}


int main(int argc, char** argv) {

    Eigen::Isometry3d deltaT, lastT, identT;
    lastT.matrix() = Eigen::Matrix4d::Identity();
    identT.matrix() = Eigen::Matrix4d::Identity();

    Eigen::Matrix4d v1_T_L;
    v1_T_L.matrix() <<    0.999952473408854,  0.006268964451975, -0.007467423398803, -0.057641264816183,
            0.006372805754146, -0.999882193502238, -0.013963622785029, 0.012413647990074,
            -0.007379006587289, -0.014010548974605, -0.999874617971481, -0.020314659994286,
            0, 0, 0, 1;

    Eigen::Matrix4d L_T_I;
    L_T_I <<    9.999976e-01, 7.553071e-04, -2.035826e-03, -8.086759e-01,
            -7.854027e-04, 9.998898e-01, -1.482298e-02, 3.195559e-01,
            2.024406e-03, 1.482454e-02, 9.998881e-01, -7.997231e-01,
            0, 0, 0, 1;

    Eigen::Matrix4d G_T_L;
    G_T_L <<    -1.857739385241e-03, -9.999659513510e-01, -8.039975204516e-03, -4.784029760483e-03,
            -6.481465826011e-03, 8.051860151134e-03, -9.999466081774e-01, -7.337429464231e-02,
            9.999773098287e-01, -1.805528627661e-03, -6.496203536139e-03, -3.339968064433e-01,
            0, 0, 0, 1;

    Eigen::Matrix4d I_Toxf_L;
    I_Toxf_L << -1.0,  0.0,  0.0, -0.0063,
            0.0, -1.0,  0.0, 0.0118,
            0.0,  0.0,  1.0, 0.0285,
            0, 0, 0, 1;


    Eigen::Matrix4d I_Toxf_GT;
    I_Toxf_GT <<     0.70992163,  0.02460003  ,  0.70385092,  0.04249269,
            -0.70414167,   0.00493623 ,  0.71004236,  0.06466842,
            0.01399269,   -0.99968519,  0.02082624, -0.01845775,
            0         ,   0          ,  0         ,  1;

    Eigen::Matrix4d GT_T_L;
//    GT_T_L <<      0.69950046, 0.71462598, -0.0029689 ,  0.23187999,
//                  -0.71462548, 0.69950584,  0.00141376, -0.0848346,
//                   0.00308707, 0.00113273,  0.99999459,  0.03652213,
//                   0,          0,          0,          1;

    GT_T_L << 0.4103729 ,  0.49340717, -0.76690511,-0.02124618,
            -0.49928795, -0.58216019, -0.64171727,-0.04847329,
            -0.76308953,  0.64624985,  0.00744949,0.01758724,
            0, 0, 0, 1;

    ros::init(argc, argv, "lego_loam");
    double r = 0.807;
    double p = 0.166;
    double h = -90.703;

    Eigen::Matrix3d Rr, Rp, Rh;
    Rr <<   1, 0, 0,
            0, cos(r), -sin(r),
            0, sin(r), cos(r);
    Rp <<   cos(p), 0, sin(p),
            0, 1, 0,
            -sin(p), 0, cos(p);
    Rh <<   cos(h), -sin(h), 0,
            sin(h), -sin(h), 0,
            0, 0, 1;
    Eigen::Matrix3d R = Rh * Rp * Rr;

    Eigen::Matrix4d T_b2v;
    T_b2v.block<3, 1>(0, 3) << 0.002, 0.004, -0.957;

    // region oxford_to_kitti_txt
//    std::ifstream infile("/home/xingyu/Downloads/registered_poses.csv");
//
//    // Check if the file was successfully opened
//    if (!infile)
//    {
//        std::cerr << "Failed to open file." << std::endl;
//        return 1;
//    }
//
//    // Create a vector to store the transformation matrices
//    std::deque<Eigen::Matrix4d> transformations;
//    std::deque<Eigen::Matrix4d> trans_kitti;
//    std::vector<std::pair<double, int>> timeCntVec;
//    std::vector<double> trans;
//
//    // Read each line of the file and store the values in the vector
//    std::string line;
//    bool firstT = false;
//    Eigen::Matrix4d matInv = Eigen::Matrix4d::Identity();
//    int readCnt = 0;
//    while (std::getline(infile, line))
//    {
//        // Split the line into tokens
//        char* token = strtok(const_cast<char*>(line.c_str()), ",");
//
//        while (token != nullptr)
//        {
//            // Convert the token to a double and add it to the vector
//            trans.push_back(std::stod(token));
//
//            // Get the next token
//            token = strtok(nullptr, ",");
//        }
//
////        Eigen::Matrix4d kitti_gt;
////        kitti_gt << trans.at(0), trans.at(1), trans.at(2), trans.at(3),
////                trans.at(4), trans.at(5), trans.at(6), trans.at(7),
////                trans.at(8), trans.at(9), trans.at(10), trans.at(11),
////                0,           0,           0,           1           ;
////
////        kitti_gt = GT_T_L * kitti_gt * GT_T_L.inverse();
////
//////        trans_kitti.push_back(kitti_gt);
////
////        transformations.push_back(kitti_gt);
//
////        timeCntVec.push_back({trans.at(4), readCnt});
//        Eigen::Quaterniond q;
//        if (!firstT){
//            q.x() = trans.at(5);
//            q.y() = trans.at(6);
//            q.z() = trans.at(7);
//            q.w() = trans.at(8);
//
//            Eigen::Matrix4d mat4d = Eigen::Matrix4d::Identity();
//            mat4d.block<3, 3>(0, 0) = q.toRotationMatrix();
//            mat4d.block<3, 1>(0, 3).x() = trans.at(2);
//            mat4d.block<3, 1>(0, 3).y() = trans.at(3);
//            mat4d.block<3, 1>(0, 3).z() = trans.at(4);
//
//            matInv = mat4d.inverse();
//            firstT = true;
//            transformations.push_back(Eigen::Matrix4d::Identity());
//            trans.clear();
//            ++readCnt;
//            continue;
//        }
//        q.x() = trans.at(5);
//        q.y() = trans.at(6);
//        q.z() = trans.at(7);
//        q.w() = trans.at(8);
//
//        Eigen::Matrix4d mat4d = Eigen::Matrix4d::Identity();
//        mat4d.block<3, 3>(0, 0) = q.toRotationMatrix();
//        mat4d.block<3, 1>(0, 3).x() = trans.at(2);
//        mat4d.block<3, 1>(0, 3).y() = trans.at(3);
//        mat4d.block<3, 1>(0, 3).z() = trans.at(4);
//        //        std::cout <<matInv * mat4d << std::endl;
//
//        transformations.push_back(matInv * mat4d);
//        trans.clear();
//        ++readCnt;
//    }
//    // Close the file
//    infile.close();
//    std::ofstream gt_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/ground_truth_pose/06.txt");
//
//    while (!transformations.empty()){
//        auto gtpose = transformations.front();
//        transformations.pop_front();
//        gt_file   <<   gtpose(0,0) << " " << gtpose(0,1) << " " << gtpose(0,2) << " " << gtpose(0, 3) << " "
//                  << gtpose(1,0) << " " << gtpose(1,1) << " " << gtpose(1,2) << " " << gtpose(1, 3) << " "
//                  << gtpose(2,0) << " " << gtpose(2,1) << " " << gtpose(2,2) << " " << gtpose(2, 3) << "\n";
//    }
//    gt_file.close();
    // endregion

    // region MCD_to_kitti_txt
    std::ifstream infile("/home/xingyu/catkin_ws/output/bag/experiments/ntu_02/ntu_02_gt.txt");

    // Check if the file was successfully opened
    if (!infile)
    {
        std::cerr << "Failed to open file." << std::endl;
        return 1;
    }

    // Create a vector to store the transformation matrices
    std::deque<Eigen::Matrix4d> transformations;
    std::deque<Eigen::Matrix4d> trans_kitti;
    std::vector<std::pair<double, int>> timeCntVec;
    std::vector<double> trans;

    // Read each line of the file and store the values in the vector
    std::string line;
    bool firstT = false;
    Eigen::Matrix4d matInv = Eigen::Matrix4d::Identity();
    int readCnt = 0;
    while (std::getline(infile, line))
    {
        // Split the line into tokens
        char* token = strtok(const_cast<char*>(line.c_str()), " ");

        while (token != nullptr)
        {
            // Convert the token to a double and add it to the vector
            trans.push_back(std::stod(token));
            // Get the next token
            token = strtok(nullptr, " ");
        }

//        Eigen::Matrix4d kitti_gt;
//        kitti_gt << trans.at(0), trans.at(1), trans.at(2), trans.at(3),
//                trans.at(4), trans.at(5), trans.at(6), trans.at(7),
//                trans.at(8), trans.at(9), trans.at(10), trans.at(11),
//                0,           0,           0,           1           ;
//
//        kitti_gt = G_T_L.inverse() * kitti_gt * G_T_L;
//
//        trans_kitti.push_back(kitti_gt);

//        timeCntVec.push_back({trans.at(4), readCnt});
        Eigen::Quaterniond q;
        if (!firstT){
            q.x() = trans.at(5);
            q.y() = trans.at(6);
            q.z() = trans.at(7);
            q.w() = trans.at(8);

            Eigen::Matrix4d mat4d = Eigen::Matrix4d::Identity();
            mat4d.block<3, 3>(0, 0) = q.toRotationMatrix();
            mat4d.block<3, 1>(0, 3).x() = trans.at(0);
            mat4d.block<3, 1>(0, 3).y() = trans.at(1);
            mat4d.block<3, 1>(0, 3).z() = trans.at(2);

            matInv = mat4d.inverse();
            firstT = true;
            transformations.push_back(Eigen::Matrix4d::Identity());
            trans.clear();
            ++readCnt;
            continue;
        }
        q.x() = trans.at(5);
        q.y() = trans.at(6);
        q.z() = trans.at(7);
        q.w() = trans.at(8);

        Eigen::Matrix4d mat4d = Eigen::Matrix4d::Identity();
        mat4d.block<3, 3>(0, 0) = q.toRotationMatrix();
        mat4d.block<3, 1>(0, 3).x() = trans.at(0);
        mat4d.block<3, 1>(0, 3).y() = trans.at(1);
        mat4d.block<3, 1>(0, 3).z() = trans.at(2);
        //        std::cout <<matInv * mat4d << std::endl;
        transformations.push_back(v1_T_L.inverse() * matInv * mat4d * v1_T_L);
        trans.clear();
        ++readCnt;
    }
    // Close the file
    infile.close();
    std::ofstream gt_file("/home/xingyu/catkin_ws/output/bag/experiments/ntu_02/ntu_02_kitti.txt");

    while (!transformations.empty()){
        auto gtpose = transformations.front();
        transformations.pop_front();
        gt_file   <<   gtpose(0,0) << " " << gtpose(0,1) << " " << gtpose(0,2) << " " << gtpose(0, 3) << " "
                  << gtpose(1,0) << " " << gtpose(1,1) << " " << gtpose(1,2) << " " << gtpose(1, 3) << " "
                  << gtpose(2,0) << " " << gtpose(2,1) << " " << gtpose(2,2) << " " << gtpose(2, 3) << "\n";
    }
    gt_file.close();
    return 0;
    // endregion



// region oxford wrap to bag
//    rosbag::Bag bag_gt, bag_pred, bagWrite;
//    std::vector<Eigen::Isometry3d> isomVec;
////    bag_pred.open("/home/xingyu/catkin_ws/output/bag/kitti_raw/08_2011_09_30_drive_0028_cp.bag", rosbag::bagmode::Read);
//
//    bagWrite.open("/home/xingyu/catkin_ws/output/bag/experiments/oxfd_02/oxfd_02.bag", rosbag::bagmode::Append);
//
////    std::ofstream gt_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/ground_truth_pose/00.txt");
////    std::ofstream pred_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/data/00_pred_kitti_10_lio_gvm.txt");
//
//
//    std::string bag_path = "/home/xingyu/Downloads/oxfd_02";
//
//    // Create a vector to hold the bag file paths
//    std::vector<std::string> bag_files;
//
//    // Iterate through the directory and find all the bag files
//    for (auto& entry : boost::filesystem::directory_iterator(bag_path))
//    {
//        std::string file_path = entry.path().string();
//
//        if (boost::filesystem::extension(file_path) == ".bag")
//        {
//            bag_files.push_back(file_path);
//        }
//    }
//
//    // Sort the bag file paths by timestamp
//    std::sort(bag_files.begin(), bag_files.end());
//
//    // Print the sorted bag file paths
//    for (const auto& file_path : bag_files)
//    {
//        bag_pred.open(file_path, rosbag::bagmode::Read);
//        std::cout << file_path << std::endl;
//        rosbag::View viewPoint(bag_pred, rosbag::TopicQuery("/os1_cloud_node/points"));
//        int pointSize = viewPoint.size();
//        int cntSync = 0;
//        for (const rosbag::MessageInstance& msg : viewPoint) {
//            sensor_msgs::PointCloud2ConstPtr pt_msg = msg.instantiate<sensor_msgs::PointCloud2>();
//            bagWrite.write("/os1_cloud_node/points", pt_msg->header.stamp, pt_msg);
//            cntSync += 1;
//            if (cntSync == pointSize){
//                std::cout << "******** Point end at: " << pt_msg->header.stamp << "********" << std::endl;
//            }
//            if (cntSync == 1){
//                std::cout << "******** Point start at: " << pt_msg->header.stamp << "********" << std::endl;
//            }
//        }
//        cntSync = 0;
//        rosbag::View viewIMU(bag_pred, rosbag::TopicQuery("/os1_cloud_node/imu"));
//        int imuSize = viewIMU.size();
//        for (const rosbag::MessageInstance& msg : viewIMU) {
//            sensor_msgs::ImuConstPtr pose_msg = msg.instantiate<sensor_msgs::Imu>();
//            bagWrite.write("/os1_cloud_node/imu", pose_msg->header.stamp, pose_msg);
////            cntSync += 1;
////            if (cntSync == imuSize){
////                std::cout << "******** IMU end at: " << pose_msg->header.stamp << "********" << std::endl;
////            }
////            if (cntSync == 1){
////                std::cout << "******** IMU start at: " << pose_msg->header.stamp << "********" << std::endl;
////            }
//        }
//        bag_pred.close();
//    }
//    bagWrite.close();
//
//
//    return 0;
// endregion

// region timeStamp correction
//    rosbag::Bag imuBag, bag_pred, bagWrite, bagModified;
//    std::vector<Eigen::Isometry3d> isomVec;
//    bag_pred.open("/home/xingyu/catkin_ws/output/bag/viral__2022-02-13-13-48-34.bag", rosbag::bagmode::Read);
////    imuBag.open("/home/xingyu/Downloads/ntu_day_02_vn100.bag", rosbag::bagmode::Read);
//
//    bagWrite.open("/home/xingyu/Downloads/ntu_04_osIMU.bag", rosbag::bagmode::Write);
//
////    std::ofstream gt_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/ground_truth_pose/00.txt");
//
//    rosbag::View viewIMU100(bag_pred, rosbag::TopicQuery("/os_cloud_node/imu"));
//    for (const rosbag::MessageInstance& msg : viewIMU100) {
//        sensor_msgs::ImuConstPtr pose_msg = msg.instantiate<sensor_msgs::Imu>();
//        bagWrite.write("/vn100/imu", pose_msg->header.stamp, pose_msg);
//    }
//
////    rosbag::View viewIMU200(bag_pred, rosbag::TopicQuery("/vn200/imu"));
////    for (const rosbag::MessageInstance& msg : viewIMU200) {
////        sensor_msgs::ImuConstPtr pose_msg = msg.instantiate<sensor_msgs::Imu>();
////        bagWrite.write("/vn200/imu", pose_msg->header.stamp, pose_msg);
////    }
//
//    rosbag::View viewPr(bag_pred, rosbag::TopicQuery("/os_cloud_node/points"));
//    std::deque<ros::Time> vecStamp;
//    for (const rosbag::MessageInstance& msg : viewPr) {
//        sensor_msgs::PointCloud2Ptr pose_msg = msg.instantiate<sensor_msgs::PointCloud2>();
//        double timeStp = pose_msg->header.stamp.toSec();
//        timeStp -= 0.1;
//        pose_msg->header.stamp = ros::Time(timeStp);
//        vecStamp.push_back(pose_msg->header.stamp);
//        bagWrite.write("/os_cloud_node/points", pose_msg->header.stamp, pose_msg);
//    }
//
//    return 0;
// endregion

// region bag2txt
//    rosbag::Bag bag_gt, bag_pred, bagWrite, bagModified;
////    std::vector<Eigen::Isometry3d> isomVec;
//    bag_pred.open("/home/xingyu/catkin_ws/output/bag/experiments/ntu_04/lio_gvm/odom_lio_gvm.bag", rosbag::bagmode::Read);
//
////    bagWrite.open("/home/xingyu/catkin_ws/output/bag/MCD_VIRAL/13/test.bag", rosbag::bagmode::Write);
//
////    std::ofstream gt_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/ground_truth_pose/00.txt");
//    std::ofstream pred_file("/home/xingyu/catkin_ws/output/bag/eva/KITTI_odometry_evaluation_tool/data/oxfd_lio_gvm/06_pred.txt");
//
//    rosbag::View viewPoint(bag_pred, rosbag::TopicQuery("/state_origin_fslio"));
//    for (const rosbag::MessageInstance& msg : viewPoint) {
////        sensor_msgs::PointCloud2ConstPtr pt_msg = msg.instantiate<sensor_msgs::PointCloud2>();
////        nav_msgs::OdometryConstPtr pose_msg = msg.instantiate<nav_msgs::Odometry>();
////        sensor_msgs::ImuConstPtr pose_msg = msg.instantiate<sensor_msgs::Imu>();
//        geometry_msgs::PoseStampedConstPtr pose_msg = msg.instantiate<geometry_msgs::PoseStamped>();
////        bagWrite.write("/vn100/imu", pose_msg->header.stamp, pose_msg);
//
//
//        auto sec =  pose_msg->header.stamp.sec;
//        auto nsec = pose_msg->header.stamp.nsec;
//
//
//        Eigen::Matrix3d rot;
//        Eigen::Quaterniond qTmp;
//        qTmp.x() = pose_msg->pose.orientation.x;
//        qTmp.y() = pose_msg->pose.orientation.y;
//        qTmp.z() = pose_msg->pose.orientation.z;
//        qTmp.w() = pose_msg->pose.orientation.w;
//        rot = qTmp.toRotationMatrix();
//
//        Eigen::Matrix4d poseNow;
//        poseNow <<      rot(0,0), rot(0,1), rot(0,2), pose_msg->pose.position.x,
//                        rot(1,0), rot(1,1), rot(1,2), pose_msg->pose.position.y,
//                        rot(2,0), rot(2,1), rot(2,2), pose_msg->pose.position.z,
//                        0, 0, 0, 1;
////        poseNow = v1_T_L * poseNow * v1_T_L.inverse();
//
//        pred_file   << poseNow(0,0) << " " << poseNow(0,1) << " " << poseNow(0,2) << " " << poseNow(0, 3) << " "
//                    << poseNow(1,0) << " " << poseNow(1,1) << " " << poseNow(1,2) << " " << poseNow(1, 3) << " "
////                << poseNow(2,0) << " " << poseNow(2,1) << " " << poseNow(2,2) << " " << poseNow(2, 3) << " " << sec << " " << nsec << "\n";
//                    << poseNow(2,0) << " " << poseNow(2,1) << " " << poseNow(2,2) << " " << poseNow(2, 3) << "\n";
//
////        geometry_msgs::PoseStamped sync;
////        sync.pose.position.x = transformations.at(cnt).block<3, 1>(0, 3).x();
////        sync.pose.position.y = transformations.at(cnt).block<3, 1>(0, 3).y();
////        sync.pose.position.z = transformations.at(cnt).block<3, 1>(0, 3).z();
////        Eigen::Quaterniond q(transformations.at(cnt).block<3, 3>(0, 0));
////        sync.pose.orientation.x = q.x();
////        sync.pose.orientation.y = q.y();
////        sync.pose.orientation.z = q.z();
////        sync.pose.orientation.w = q.w();
////        sync.header = pose_msg->header;
////        bagWrite.write("/sync", pose_msg->header.stamp, sync);
//    }
//    bagWrite.close();
//    bag_pred.close();
//    pred_file.close();
//    return 0;
    // endregion


//    PointCloudXYZI::Ptr sourceCloud(new PointCloudXYZI());
//    PointCloudXYZI::Ptr targetCloud(new PointCloudXYZI());

//    pcl::PointCloud<pcl::PointXYZI>::Ptr sourceCloud;
//    pcl::PointCloud<pcl::PointXYZI>::Ptr targetCloud;
//
//    vector<PointVector>  Nearest_Points;
//
//    sourceCloud.reset(new pcl::PointCloud<pcl::PointXYZI>());
//    targetCloud.reset(new pcl::PointCloud<pcl::PointXYZI>());
//
//    pcl::io::loadPCDFile<pcl::PointXYZI>("/home/xingyu/catkin_ws/output/bag/experiments/ntu_04/lio_gvm/singleFrame/58.pcd", *sourceCloud);
//    pcl::io::loadPCDFile<pcl::PointXYZI>("/home/xingyu/catkin_ws/output/bag/experiments/ntu_04/lio_gvm/hashMap_binComp.pcd", *targetCloud);
//    Nearest_Points.resize(sourceCloud->size());
//
//    Eigen::Matrix4f trans;
//    trans <<        0.9986301, -0.0018265, -0.0522934,     0.2,
//                    -0.0018265,  0.9975646, -0.0697246,   0,
//                     0.0522934,  0.0697246,  0.9961947 ,  0,
//                0, 0, 0, 1;
//    pcl::transformPointCloud(*sourceCloud, *sourceCloud, trans);
//    pcl::io::savePCDFileBinaryCompressed("/home/xingyu/catkin_ws/output/bag/experiments/ntu_04/lio_gvm/transed.pcd", *sourceCloud);
//
//    return 0;


    // nearest search
//    for (int i = 0; i < sourceCloud->size(); i++) {
//        pcl::PointXYZI &point_world = sourceCloud->points[i];
//
//        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
//
//        auto &points_near = Nearest_Points[i];
//
//        /** Find the closest surfaces in the map **/
//        ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
//        point_selected_surf[i] =
//                points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5
//
//                                                                ? false : true;
//
//
//        if (!point_selected_surf[i]) continue;
//
//        VF(4)
//                pabcd;
//        point_selected_surf[i] = false;
//        if (esti_plane(pabcd, points_near, 0.1f)) {
//            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
//            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());
//
//            if (s > 0.9) {
//                point_selected_surf[i] = true;
//                normvec->points[i].x = pabcd(0);
//                normvec->points[i].y = pabcd(1);
//                normvec->points[i].z = pabcd(2);
//                normvec->points[i].intensity = pd2;
//                res_last[i] = abs(pd2);
//            }
//        }
//    }



//    pred_file.close();
//    bagWrite.close();
//    odomAftMapped.pose.pose.position
//    pubOdom.publish(odomAftMapped);
}

