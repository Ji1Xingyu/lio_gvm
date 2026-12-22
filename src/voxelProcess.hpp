//
// Created by xingyu on 21/11/22.
//

#ifndef LIO_GVM_VOXELPROCESS_HPP
#define LIO_GVM_VOXELPROCESS_HPP

//
// Created by xingyu on 28/10/22.
//

#include <octomap/octomap.h>
#include <octomap/ColorOcTree.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/range_image/range_image.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>
#include <pcl/registration/icp.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Eigenvalues>
#include <eigen3/Eigen/SVD>

#include <ceres/ceres.h>

#include "pointType.h"
#include "common_lib.h"

#define VOXEL_EMPTY 10000.0

enum PCA_METHOD{EIGEN = 1, PCL, OUST128}; //{1, 2, 3}

enum VOXEL_LABEL{POLE = 1, GROUND = 2, LINE, WALL};

enum HASH_ACTION{CURRENT = 1, GLOBAL = 2};

static std::uint16_t N_SCAN = 128;
static std::uint16_t Horizon_SCAN = 1024;

// HASH VALUE
struct M_POINT
{
    float xyz[3];
    int count = 0;
    uint8_t seqNum, label;
};


class VOXEL_CONTENT_TEMP
{
public:
    pcl::PointCloud<PointType>::Ptr cloud;
    uint8_t label;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    VOXEL_CONTENT_TEMP(){
        cloud.reset(new pcl::PointCloud<PointType>());
    };
};


// don't have to store all the points, only need the eigenFactor ?
class VOXEL_CONTENT
{
public:
    uint8_t label;
    Eigen::Matrix3d covMat;
    Eigen::Vector3d mu;
    Eigen::Vector3d muLocal;
    Eigen::Matrix3d eigenVec;
    Eigen::RowVector3d eigenVal;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    VOXEL_CONTENT(){
        label = 0;
        mu.setZero();
        covMat.setZero();
        eigenVec.setZero();
        eigenVal.setZero();
    };
};

// HASH KEY
class VOXEL_LOC
{
public:
    int64_t x, y, z;

    VOXEL_LOC(int64_t vx=0, int64_t vy=0, int64_t vz=0):
            x(vx), y(vy), z(vz){}

    bool operator == (const VOXEL_LOC &other) const
    {
        return (x==other.x && y==other.y && z==other.z);
    }

    bool operator != (const VOXEL_LOC &other) const
    {
        return (x!=other.x || y!=other.y || z!=other.z);
    }

    void operator = (const VOXEL_LOC &other){
        x = other.x;
        y = other.y;
        z = other.z;
    }

    void reset(int64_t dx, int64_t dy, int64_t dz){
        x += dx;
        y += dy;
        z += dz;
    }

};

#define MapType std::unordered_map<VOXEL_LOC, VOXEL_CONTENT>
#define MapTypeTemp std::unordered_map<VOXEL_LOC, VOXEL_CONTENT_TEMP>

// reload HASH FUNCTION
namespace std
{
    template<>
    struct hash<VOXEL_LOC>
    {
        size_t operator() (const VOXEL_LOC &s) const
        {
            // region online HASH Function
            // const size_t p0 = 73856093;
            // const size_t p1 = 19349669;
            // const size_t p2 = 83492791;
            // const size_t res = ((size_t)s.x * p0)^((size_t)s.y * p1)^((size_t)s.z * p2);
            // return res;
            // endregion

            // region BALM HASH Function
            // using std::size_t; using std::hash;
            // return ((hash<int64_t>()(s.x) ^ (hash<int64_t>()(s.y) << 1)) >> 1) ^ (hash<int64_t>()(s.z) << 1);
            // endregion

            // region Faster-LIO HASH Function
            return size_t(((s.x) * 73856093) ^ ((s.y) * 471943) ^ ((s.z) * 83492791)) % 10000000;
            // endregion
        }
    };
}


class NeighborIter6{
public:
    std::vector<VOXEL_LOC> voxelVec;

    NeighborIter6(const VOXEL_LOC& pos){
        voxelVec.clear();
        VOXEL_LOC nh1(pos.x + 1, pos.y, pos.z);
        voxelVec.push_back(nh1);
        VOXEL_LOC nh2(pos.x - 1, pos.y, pos.z);
        voxelVec.push_back(nh2);
        VOXEL_LOC nh3(pos.x, pos.y - 1, pos.z);
        voxelVec.push_back(nh3);
        VOXEL_LOC nh4(pos.x, pos.y + 1, pos.z);
        voxelVec.push_back(nh4);
        VOXEL_LOC nh5(pos.x, pos.y, pos.z + 1);
        voxelVec.push_back(nh5);
        VOXEL_LOC nh6(pos.x, pos.y, pos.z - 1);
        voxelVec.push_back(nh6);
    };
};


struct costVGICP
{
    costVGICP(Eigen::Vector3d t_a, Eigen::Matrix3d R_a, Eigen::Matrix3d cov_inv)
            : t_a_(t_a) {
        cov_inv_ = cov_inv;
        R_a_ = R_a;
    }

    template <typename T>
    bool operator()(const T *delta_r_t, T *residual) const
    {

        Eigen::Matrix<T, 3, 1> t_a_T_{T(t_a_.x()), T(t_a_.y()), T(t_a_.z())};
        Eigen::Matrix<T, 6, 1> delta_r_t_T_;
        delta_r_t_T_ << delta_r_t[0], delta_r_t[1], delta_r_t[2], delta_r_t[3], delta_r_t[4], delta_r_t[5];

        Eigen::Matrix<T, 3, 6> R_I_T_;
        R_I_T_. template block<3, 3>(0, 0) = R_a_.cast<T>();
        Eigen::Matrix<T, 3, 3> identity;
        identity.setIdentity();
        R_I_T_. template block<3, 3>(0, 3) = identity;


        Eigen::Matrix<T, 3, 3> cov_inv_T_;
        cov_inv_T_ = cov_inv_.cast<T>();

        Eigen::Matrix<T, 3, 1> mu_ = t_a_T_ + R_I_T_ * delta_r_t_T_;
        T resTemp = mu_.transpose() * cov_inv_T_ * mu_;
        residual[0] = resTemp;

        return true;
    }

    static ceres::CostFunction *Create(const Eigen::Vector3d t_a, const Eigen::Matrix3d R_a, const Eigen::Matrix3d cov_inv)
    {
        return (new ceres::AutoDiffCostFunction<
                costVGICP, 1, 6>(
                new costVGICP(t_a, R_a, cov_inv)));
    }

    Eigen::Vector3d t_a_;
    Eigen::Matrix3d cov_inv_;
    Eigen::Matrix3d R_a_;
};




#endif //LIO_GVM_VOXELPROCESS_HPP
