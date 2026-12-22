#ifndef FAST_GICP_FAST_VGICP_VOXEL_HPP
#define FAST_GICP_FAST_VGICP_VOXEL_HPP

#include <unordered_map>
#include <boost/functional/hash.hpp>

#include <unordered_map>
#include <shared_mutex>
#include <mutex>
#include <omp.h>
#include <thread>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/search/kdtree.h>
#include <pcl/registration/registration.h>

#include "fast_vgicp/gicp_settings.hpp"


namespace fast_gicp {

    static std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> region_growing(bool upFlag){
        if (upFlag){
            return std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>>{
                    Eigen::Vector3i(1, 0, 0),
                    Eigen::Vector3i(-1, 0, 0),
                    Eigen::Vector3i(0, 1, 0),
                    Eigen::Vector3i(0, -1, 0),
                    Eigen::Vector3i(1, 1, 0),
                    Eigen::Vector3i(-1, -1, 0),
                    Eigen::Vector3i(1, -1, 0),
                    Eigen::Vector3i(-1, 1, 0),
            };
        } else {
            return std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>>{
                    Eigen::Vector3i(0, 0, 1),
                    Eigen::Vector3i(0, 0, -1),
            };
        }
    }


    static std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> neighbor_offsets(NeighborSearchMethod search_method) {
        switch(search_method) {
            // clang-format off
            default:
                std::cerr << "unsupported neighbor search method" << std::endl;
                abort();
            case NeighborSearchMethod::DIRECT1:
                return std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>>{
                        Eigen::Vector3i(0, 0, 0)
                };
            case NeighborSearchMethod::DIRECT7:
                return std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>>{
                        Eigen::Vector3i(0, 0, 0),
                        Eigen::Vector3i(1, 0, 0),
                        Eigen::Vector3i(-1, 0, 0),
                        Eigen::Vector3i(0, 1, 0),
                        Eigen::Vector3i(0, -1, 0),
                        Eigen::Vector3i(0, 0, 1),
                        Eigen::Vector3i(0, 0, -1)
                };
            case NeighborSearchMethod::DIRECT27:
                break;
                // clang-format on
        }

        std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> offsets27;
        for(int i = 0; i < 3; i++) {
            for(int j = 0; j < 3; j++) {
                for(int k = 0; k < 3; k++) {
                    offsets27.push_back(Eigen::Vector3i(i - 1, j - 1, k - 1));
                }
            }
        }
        return offsets27;
    }

    class Vector3iHash {
    public:
        size_t operator()(const Eigen::Vector3i& x) const {
            size_t seed = 0;
            boost::hash_combine(seed, x[0]);
            boost::hash_combine(seed, x[1]);
            boost::hash_combine(seed, x[2]);
            return seed;
        }
    };

    struct GaussianVoxel {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        using Ptr = std::shared_ptr<GaussianVoxel>;

        GaussianVoxel() {
            num_points = 0;
            mean.setZero();
            cov.setZero();
        }
        virtual ~GaussianVoxel() {}

        virtual void append(const Eigen::Vector4d& mean_, const Eigen::Matrix4d& cov_) = 0;

        virtual void finalize() = 0;

    public:
        int num_points;
        Eigen::Vector4d mean;
        Eigen::Matrix4d cov;
    };

    // region gaussianVoxelMap
    struct MultiplicativeGaussianVoxel : GaussianVoxel {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        MultiplicativeGaussianVoxel() : GaussianVoxel() {}
        virtual ~MultiplicativeGaussianVoxel() {}

        virtual void append(const Eigen::Vector4d& mean_, const Eigen::Matrix4d& cov_) override {
            num_points++;
            Eigen::Matrix4d cov_inv = cov_;
            cov_inv(3, 3) = 1;
            cov_inv = cov_inv.inverse().eval();

            cov += cov_inv;
            mean += cov_inv * mean_;
        }

        virtual void finalize() override {
            cov(3, 3) = 1;
            mean[3] = 1;

            cov = cov.inverse().eval();
            mean = (cov * mean).eval();
        }
    };

    struct AdditiveGaussianVoxel : GaussianVoxel {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        AdditiveGaussianVoxel() : GaussianVoxel() {}
        virtual ~AdditiveGaussianVoxel() {}

        virtual void append(const Eigen::Vector4d& mean_, const Eigen::Matrix4d& cov_) override {
            num_points++;
            mean += mean_;
            cov += cov_;
        }

        virtual void finalize() override {
            mean /= num_points;
            cov /= num_points;
        }
    };

    // region GaussianVoxelMap
//    template<typename PointT>
//    class GaussianVoxelMap {
//    public:
//        GaussianVoxelMap(double resolution, VoxelAccumulationMode mode) : voxel_resolution_(resolution), voxel_mode_(mode) {}
//
//        //don't need to init targetMap, because all voxels are created with state::SENIOR.
//        void create_voxelmap(const pcl::PointCloud<PointT>& cloud, const std::vector<Eigen::Matrix4d, Eigen::aligned_allocator<Eigen::Matrix4d>>& covs) {
//            vecCoord.clear();
//            voxels_.clear();
//            for(int i = 0; i < cloud.size(); i++) {
//                Eigen::Vector3i coord = voxel_coord(cloud.at(i).getVector4fMap().template cast<double>());
//
//                auto found = voxels_.find(coord);
//                if(found == voxels_.end()) {
//                    GaussianVoxel::Ptr voxel;
//                    switch(voxel_mode_) {
//                        case VoxelAccumulationMode::ADDITIVE:
//                        case VoxelAccumulationMode::ADDITIVE_WEIGHTED:
//                            voxel = std::shared_ptr<AdditiveGaussianVoxel>(new AdditiveGaussianVoxel);
//                            break;
//                        case VoxelAccumulationMode::MULTIPLICATIVE:
//                            voxel = std::shared_ptr<MultiplicativeGaussianVoxel>(new MultiplicativeGaussianVoxel);
//                            break;
//                    }
//                    found = voxels_.insert(found, std::make_pair(coord, voxel));
//                    vecCoord.push_back(coord);
//                }
//
//                auto& voxel = found->second;
//                voxel->append(cloud.at(i).getVector4fMap().template cast<double>(), covs[i]);
//            }
//
//            //
//            for(auto& voxel : voxels_) {
//                voxel.second->finalize();
//            }
//        }
//
//        Eigen::Vector3i voxel_coord(const Eigen::Vector4d& x) const {
//            return (x.array() / voxel_resolution_ - 0.5).floor().template cast<int>().template head<3>();
//        }
//
//        Eigen::Vector4d voxel_origin(const Eigen::Vector3i& coord) const {
//            Eigen::Vector3d origin = (coord.template cast<double>().array() + 0.5) * voxel_resolution_;
//            return Eigen::Vector4d(origin[0], origin[1], origin[2], 1.0f);
//        }
//
//        GaussianVoxel::Ptr lookup_voxel(const Eigen::Vector3i& coord) const {
//            auto found = voxels_.find(coord);
//            if(found == voxels_.end()) {
//                return nullptr;
//            }
//
//            return found->second;
//        }
//
//        std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> vecCoord;
//
//    private:
//        double voxel_resolution_;
//        VoxelAccumulationMode voxel_mode_;
//
//        using VoxelMap = std::unordered_map<Eigen::Vector3i, GaussianVoxel::Ptr, Vector3iHash, std::equal_to<Eigen::Vector3i>, Eigen::aligned_allocator<std::pair<const Eigen::Vector3i, GaussianVoxel::Ptr>>>;
//        VoxelMap voxels_;
//    };
    // endregion

    // endregion

    struct GaussianVoxelDyn : GaussianVoxel {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        using Ptr = std::shared_ptr<GaussianVoxelDyn>;

        GaussianVoxelDyn() : GaussianVoxel() {
            state = VOXEL_STATE::SENIOR;
            type = VOXEL_TYPE::OTHERS;
            candidate = VOXEL_GEO::OTHERS;

            num_voxel_updated = 0;
        }
        virtual ~GaussianVoxelDyn() {}

    public:
        VOXEL_STATE state;
        VOXEL_TYPE type;
        VOXEL_GEO candidate;
        int num_voxel_updated;
    };


    struct MultiplicativeGaussianVoxelDyn : GaussianVoxelDyn {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        MultiplicativeGaussianVoxelDyn() : GaussianVoxelDyn() {}
        virtual ~MultiplicativeGaussianVoxelDyn() {}

        virtual void append(const Eigen::Vector4d& mean_, const Eigen::Matrix4d& cov_) override {
            num_points++;
            Eigen::Matrix4d cov_inv = cov_;
            cov_inv(3, 3) = 1;
            cov_inv = cov_inv.inverse().eval();

            cov += cov_inv;
            mean += cov_inv * mean_;
        }

        virtual void finalize() override {
            cov(3, 3) = 1;
            mean[3] = 1;

            cov = cov.inverse().eval();
            mean = (cov * mean).eval();
        }
    };

    struct AdditiveGaussianVoxelDyn : GaussianVoxelDyn {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        AdditiveGaussianVoxelDyn() : GaussianVoxelDyn() {}
        virtual ~AdditiveGaussianVoxelDyn() {}

        virtual void append(const Eigen::Vector4d& mean_, const Eigen::Matrix4d& cov_) override {
            num_points++;
            mean += mean_;
            cov += cov_;
        }

        virtual void finalize() override {
            mean /= num_points;
            cov /= num_points;
        }
    };

    template<typename  PointT>
    class GaussianVoxelMapDyn {
    public:
        GaussianVoxelMapDyn(double resolution, VoxelAccumulationMode mode) : voxel_resolution_(resolution), voxel_mode_(mode) {
        }


        /**
         *  @brief  create voxelmap of provided cloud & covs transformed by T.
         *  @param  cloud, covs - cloud & cov_vector under lidar frame.
         *  @param  T - G_T_L;
         *  @brief  if T is provided this function will transform cloud, covs
         *          to global coord and build a voxelmap under global coord.
         *
         */
        void create_voxelmap(const pcl::PointCloud<PointT>& cloud, const std::vector<Eigen::Matrix4d, Eigen::aligned_allocator<Eigen::Matrix4d>>& covs,
                             const Eigen::Isometry3d& T = Eigen::Isometry3d::Identity()) {
            // a fast clear() for voxels_
            VoxelMap tmp;
            voxels_.swap(tmp);
            vecCoord.clear();
//            vecCoord.clear();

            for(int i = 0; i < cloud.size(); i++) {
                Eigen::Vector4d ptG = cloud.at(i).getVector4fMap().template cast<double>();
                ptG = T * ptG;
                Eigen::Vector3i coord = voxel_coord(ptG);

                auto found = voxels_.find(coord);
                if(found == voxels_.end()) {
                    GaussianVoxelDyn::Ptr voxel;
                    switch(voxel_mode_) {
                        case VoxelAccumulationMode::ADDITIVE:
                        case VoxelAccumulationMode::ADDITIVE_WEIGHTED:
                            voxel = std::shared_ptr<AdditiveGaussianVoxelDyn>(new AdditiveGaussianVoxelDyn);
                            break;
                        case VoxelAccumulationMode::MULTIPLICATIVE:
                            voxel = std::shared_ptr<MultiplicativeGaussianVoxelDyn>(new MultiplicativeGaussianVoxelDyn);
                            break;
                    }
                    found = voxels_.insert(found, std::make_pair(coord, voxel));
                    vecCoord.push_back(coord);
                }

                auto& voxel = found->second;
                voxel->append(ptG, T.matrix() * covs[i] * T.matrix().transpose());
            }

            //
            for(auto& voxel : voxels_) {
                voxel.second->finalize();
            }
        }

        Eigen::Vector3i voxel_coord(const Eigen::Vector4d& x) const {
            return (x.array() / voxel_resolution_ - 0.5).floor().template cast<int>().template head<3>();
        }

        Eigen::Vector4d voxel_origin(const Eigen::Vector3i& coord) const {
            Eigen::Vector3d origin = (coord.template cast<double>().array() + 0.5) * voxel_resolution_;
            return Eigen::Vector4d(origin[0], origin[1], origin[2], 1.0f);
        }

        GaussianVoxelDyn::Ptr lookup_voxel(const Eigen::Vector3i& coord) const {
            auto found = voxels_.find(coord);
            if(found == voxels_.end()) {
                return nullptr;
            }
            return found->second;
        }

        /**
         *  @brief  calculate similarity of two covariance matrices
         *  @param  cov1, cov2 - covariance matrix of voxel i & j.
         *
         */
        double similarity(const Eigen::Matrix4d& cov1, const Eigen::Matrix4d& cov2){
            double det1 = cov1.block<3, 3>(0, 0).determinant();
            double det2 = cov2.block<3, 3>(0, 0).determinant();
            double detSum = ((cov1.block<3, 3>(0, 0) + cov2.block<3, 3>(0, 0)) / 2.0).determinant();
            double st = sqrt(sqrt(det1)) * sqrt(sqrt(det2)) / sqrt(detSum);
            return st;
        }


        /**
         *  @brief  update voxel type
         *  @param  vox - voxel to be modified.
         *
         *  This function will perform voxel growing to justify
         *  the type of voxels
         */
        void updateVoxelType(Eigen::Vector3i& coord, GaussianVoxelDyn::Ptr& vox){

            switch (vox->candidate) {
                case VOXEL_GEO::LINE:
                    for (const auto &offset: region_growing(false)) {
                        auto voxOffset = this->lookup_voxel(offset + coord);
                        if (voxOffset != nullptr && similarity(voxOffset->cov, voxels_[coord]->cov) > 0.6){
                            vox->type = VOXEL_TYPE::POLE;
                            return;
                        }
                    }
                    break;
                case VOXEL_GEO::PLANE:
                    for (const auto &offset: region_growing(true)) {
                        auto voxOffset = this->lookup_voxel(offset + coord);
                        if (voxOffset != nullptr && similarity(voxOffset->cov, voxels_[coord]->cov) > 0.6){
                            vox->type = VOXEL_TYPE::WALL;
                            return;
                        }
                    }
                    break;
                case VOXEL_GEO::GROUND:
                    for (const auto &offset: region_growing(true)) {
                        auto voxOffset = this->lookup_voxel(offset + coord);
                        if (voxOffset != nullptr && similarity(voxOffset->cov, voxels_[coord]->cov) > 0.6){
                            vox->type = VOXEL_TYPE::GROUND;
                            return;
                        }
                    }
                    break;
                case VOXEL_GEO::OTHERS:
                    break;
            }

        }

        /**
         *  @brief  update voxel Geo
         *  @param  vox - voxel to be modified.
         *
         *  This function will perform SVD on the covariance matrix of the voxel
         *  to justify the Geo Type
         */
        void updateVoxelGeo(GaussianVoxelDyn::Ptr& vox){
            Eigen::Matrix3d cov = vox->cov.block<3, 3>(0, 0);
            // test: only U
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov.block<3, 3>(0, 0), Eigen::ComputeFullU);
            // large ---> small
            Eigen::Matrix3d U = svd.matrixU();
            Eigen::Vector3d values = svd.singularValues();
            double linearity, flatness, dirNorm;

            flatness = sqrt(values[0] * values[0] + values[1] * values[1]) / values[2];
            linearity = values[0] / sqrt(values[1] * values[1] + values[2] * values[2]);
            dirNorm = atan(U.col(2)[2] / sqrt(U.col(2)[0] * U.col(2)[0] +
                                              U.col(2)[1] * U.col(2)[1])) * 180 / M_PI;
            if (abs(dirNorm) < 20 && flatness > 10 && linearity < 4) {
                vox->candidate =VOXEL_GEO::PLANE;
                return;
            }
            if (abs(dirNorm) < 20 && linearity > 4) {
                vox->candidate =VOXEL_GEO::LINE;
                return;
            }
            if (abs( abs(dirNorm) - 90 ) < 15 && flatness > 10 && linearity < 3 && vox->mean.z() < 0 ) {
                vox->candidate = VOXEL_GEO::GROUND;
                return;
            }
            vox->candidate = VOXEL_GEO::OTHERS;
        }

        /**
         *  @brief  update voxels in local map
         *  @param  vox_x_thd - transformed Voxel Coord thd, under current coord;
         *  @param  T - transformation matrix;
         *  @param  sourceMap - voxel map of current scan;
         *
         *  This function will \n
         *      1).  extract voxels from local map to global pool \n
         *      2).   update voxels from sourceMap (multi-threads) \n
         *      3).  update voxels from global pool
         */
        void updateTargetMap (const GaussianVoxelMapDyn<PointT>& sourceMap, const std::vector<std::pair<int, GaussianVoxelDyn::Ptr>>& correspondences,
                              const int num_threads,
                              const double similarity_thd, const Eigen::Isometry3d& T,
                              const std::uint8_t vox_x_thd, const std::uint8_t vox_y_thd, const std::uint8_t vox_z_thd,
                              const std::uint8_t fresh_thd, const std::uint8_t senior_thd ){
            std::shared_mutex map_mutex;

            // first determine the voxel Geo Type
            // test
//#pragma omp parallel for num_threads(num_threads) schedule(guided, 8)
//            for (int i = 0; i < vecCoord.size(); ++i) {
//                auto coordMap = vecCoord.at(i);
//                auto vox = voxels_[coordMap];
//                std::unique_lock<std::shared_mutex> lock1(map_mutex);
//                updateVoxelGeo(vox);
//            }

            // then justify the voxel Type
//#pragma omp parallel for num_threads(num_threads) schedule(guided, 8)
//            for (int i = 0; i < vecCoord.size(); ++i) {
//                auto coordMap = vecCoord.at(i);
//                GaussianVoxelDyn::Ptr vox = voxels_[coordMap];
//                std::unique_lock<std::shared_mutex> lock1(map_mutex);
//                updateVoxelType(coordMap, vox);
//            }

            // transfer map_thd to current frame;
            double xU, xD, yU, yD, zU, zD;
            xU = vox_x_thd + T.translation().x();
            yU = vox_y_thd + T.translation().y();
            zU = vox_z_thd + T.translation().z();
            xD = -vox_x_thd + T.translation().x();
            yD = -vox_y_thd + T.translation().y();
            zD = -vox_z_thd + T.translation().z();

            // local map ---> global pool
            // local map ---> discard
//            for (auto it = vecCoord.begin(); it != vecCoord.end();) {
//                Eigen::Vector3i coord = *it;
//                auto voxel = voxels_[coord];
//                if (voxel->mean.x() > xU || voxel->mean.y() > yU || voxel->mean.z() > zU ||
//                    voxel->mean.x() < xD || voxel->mean.y() < yD || voxel->mean.z() < zD){
////                    && voxel->type != VOXEL_TYPE::OTHERS){
////                    if (voxels_[coord]->state == VOXEL_STATE::FIXED && !globalPool_.contains(coord)) {
////                        globalPool_.insert(std::pair(coord, voxel));
////                        vecGlobal.push_back(coord);
////                    }
//                    it = vecCoord.erase(it);
//                    voxels_.erase(coord);
//                } else ++it;
//            }
            // current scan ---> local map
#pragma omp parallel for num_threads(num_threads) schedule(guided, 8)
            for (int i = 0; i < sourceMap.vecCoord.size(); ++i) {
                const auto coordSrc = sourceMap.vecCoord.at(i);
                GaussianVoxelDyn::Ptr voxSrc = sourceMap.lookup_voxel(coordSrc);

                if (!voxels_.contains(coordSrc)) {
                    std::unique_lock<std::shared_mutex> lock1(map_mutex);
                    voxSrc->state = VOXEL_STATE::FRESH;
                    voxSrc->num_voxel_updated = 0;
                    voxels_[coordSrc] = voxSrc;
                    vecCoord.push_back(coordSrc);
                } else {
                    std::unique_lock<std::shared_mutex> lock1(map_mutex);
                    auto& voxTarget = voxels_[coordSrc];
                    updateVoxelState(voxTarget, voxSrc, similarity_thd, fresh_thd, senior_thd);
                }
            }

            // global pool ---> local map
            // traverse through global pool or bound box ?
//            for (int i = 0; i < vecGlobal.size(); ++i) {
//                auto coordPool = vecGlobal.at(i);
//                auto voxPool = globalPool_[coordPool];
//                if (voxPool->mean.x() < xU && voxPool->mean.y() < yU && voxPool->mean.z() < zU &&
//                    voxPool->mean.x() > xD && voxPool->mean.y() > yD && voxPool->mean.z() > zD){
//                    voxels_[coordPool] = voxPool;
//                    if (!voxels_.contains(coordPool)){
//                        vecCoord.push_back(coordPool);
//                    }
//                }
//            }
        }

        void updateVoxelState(GaussianVoxelDyn::Ptr& vox, GaussianVoxelDyn::Ptr& voxSrc, const double sim_thd,
                              const std::uint8_t fresh_thd, const std::uint8_t senior_thd){
            double sim = similarity(vox->cov, voxSrc->cov);
            if (sim < sim_thd)
                return;
            ++vox->num_voxel_updated;
            switch (vox->state) {
                case VOXEL_STATE::FRESH:
                    if (vox->num_voxel_updated < fresh_thd) {
                        updateVoxelCoef(vox, voxSrc);
                        return;
                    }
                    vox->state = VOXEL_STATE::SENIOR;
                    vox->num_voxel_updated = 0;
                    return;

                case VOXEL_STATE::SENIOR:
                    if (vox->num_voxel_updated < senior_thd) {
                        updateVoxelCoef(vox, voxSrc);
                        return;
                    }
                    vox->state = VOXEL_STATE::FIXED;
                    vox->num_voxel_updated = 0;
                    return;
            }
        }

        void updateVoxelCoef(GaussianVoxelDyn::Ptr& voxTarget, GaussianVoxelDyn::Ptr& voxSrc){
            switch (voxel_mode_) {
                case VoxelAccumulationMode::ADDITIVE:
                case VoxelAccumulationMode::ADDITIVE_WEIGHTED:
                    voxTarget->mean = ( voxTarget->mean + voxSrc->mean ) / 2.0;
                    voxTarget->cov = ( voxTarget->cov + voxSrc->cov ) / 2.0;
                    return;
                case VoxelAccumulationMode::MULTIPLICATIVE:

                    Eigen::Matrix4d cov_inv = voxSrc->cov;
                    cov_inv(3, 3) = 1;
                    cov_inv = cov_inv.inverse().eval();

                    voxTarget->cov += cov_inv;
                    voxTarget->mean += cov_inv * voxSrc->mean;

                    voxTarget->cov(3, 3) = 1;
                    voxTarget->mean[3] = 1;

                    voxTarget->cov = voxTarget->cov.inverse().eval();
                    voxTarget->mean = (voxTarget->cov *voxTarget-> mean).eval();
                    return;
            }

        }
    public:



        // parameters
        double voxel_resolution_;
        VoxelAccumulationMode voxel_mode_;

        using VoxelMap = std::unordered_map<Eigen::Vector3i, GaussianVoxelDyn::Ptr, Vector3iHash, std::equal_to<Eigen::Vector3i>, Eigen::aligned_allocator<std::pair<const Eigen::Vector3i, GaussianVoxelDyn::Ptr>>>;
        VoxelMap voxels_;
        VoxelMap globalPool_;
        std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> vecCoord;
        std::vector<Eigen::Vector3i, Eigen::aligned_allocator<Eigen::Vector3i>> vecGlobal;
    };
}  // namespace fast_gicp

#endif