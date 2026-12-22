#ifndef FAST_GICP_FAST_VGICP_IMPL_HPP
#define FAST_GICP_FAST_VGICP_IMPL_HPP

#include <atomic>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/search/kdtree.h>
#include <pcl/registration/registration.h>

#include "so3/so3.hpp"
#include "fast_vgicp/fast_vgicp.hpp"

//#include "common_lib.h"

namespace fast_gicp {

    #define MAT_SKEW(v) 0.0,-v[2],v[1],v[2],0.0,-v[0],-v[1],v[0],0.0
    #define VEC_F_ARRAY(v)        v[0],v[1],v[2]


    template <typename PointSource, typename PointTarget>
    FastVGICP<PointSource, PointTarget>::FastVGICP() : FastGICP<PointSource, PointTarget>() {
        this->reg_name_ = "FastVGICP";

        voxel_resolution_ = 1.0;
        search_method_ = NeighborSearchMethod::DIRECT1;
        voxel_mode_ = VoxelAccumulationMode::ADDITIVE;
        regularizationMethod = RegularizationMethod::PLANE;

        map_x = map_y = 20.0;
        map_z = 8.0;
    }

    template <typename PointSource, typename PointTarget>
    FastVGICP<PointSource, PointTarget>::~FastVGICP() {}

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setResolution(double resolution) {
        voxel_resolution_ = resolution;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setOptCoeff(double wall, double ground, double pole) {
        wall_coef = wall;
        gnd_coef = ground;
        pole_coef = pole;
    }

    template <typename PointSource, typename PointTarget>
    double FastVGICP<PointSource, PointTarget>::similarity(const Eigen::Matrix4d& cov1, const Eigen::Matrix4d& cov2){
        double det1 = cov1.block<3, 3>(0, 0).determinant();
        double det2 = cov2.block<3, 3>(0, 0).determinant();
        double detSum = ((cov1.block<3, 3>(0, 0) + cov2.block<3, 3>(0, 0)) / 2.0).determinant();
        double st = sqrt(sqrt(det1)) * sqrt(sqrt(det2)) / sqrt(detSum);
        return st;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setNeighborSearchMethod(NeighborSearchMethod method) {
        search_method_ = method;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setMeasureNoise(double r) {
        r_ = r;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setVoxelAccumulationMode(VoxelAccumulationMode mode) {
        voxel_mode_ = mode;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setMapBound(double x, double y, double z) {
        map_x = x;
        map_y = y;
        map_z = z;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setFreNSenThd(int fresh, int senior) {
        fresh_thd = fresh;
        senior_thd = senior;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setSimilarity(double similarity) {
        similarity_thd = similarity;
    }


    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::swapSourceAndTarget() {
        input_.swap(target_);
        source_kdtree_.swap(target_kdtree_);
        source_covs_.swap(target_covs_);
        voxelmap_.reset(new GaussianVoxelMapDyn<PointTarget>(voxel_resolution_, voxel_mode_));
        voxel_correspondences_.clear();
        voxel_mahalanobis_.clear();
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::setInputTarget(const PointCloudTargetConstPtr& cloud) {
//        if (target_ == cloud) {
//            return;
//        }
        FastGICP<PointSource, PointTarget>::setInputTarget(cloud);
        sourcemap_.reset(new GaussianVoxelMapDyn<PointSource>(voxel_resolution_, voxel_mode_));
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::computeTransformation(PointCloudSource& output, const Matrix4& guess) {
        FastGICP<PointSource, PointTarget>::computeTransformation(output, guess);
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::update_correspondences(const Eigen::Isometry3d& trans) {
        voxel_correspondences_.clear();
        auto offsets = neighbor_offsets(search_method_);

        std::vector<std::vector<std::pair<int, GaussianVoxelDyn::Ptr>>> corrs(num_threads_);
        for (auto& c : corrs) {
            c.reserve((input_->size() * offsets.size()) / num_threads_);
        }
// test: single thread temporarily
#pragma omp parallel for num_threads(num_threads_) schedule(guided, 8)
        for (int i = 0; i < input_->size(); i++) {
            const Eigen::Vector4d mean_A = input_->at(i).getVector4fMap().template cast<double>();
            Eigen::Vector4d transed_mean_A = trans * mean_A;
            Eigen::Vector3i coord = voxelmap_->voxel_coord(transed_mean_A);

            for (const auto& offset : offsets) {
                auto voxel = voxelmap_->lookup_voxel(coord + offset);
                // test
                if (voxel != nullptr  && voxel->state != VOXEL_STATE::FRESH) {
                    if (similarity(target_covs_[i], voxel->cov) > similarity_thd){
                        corrs[omp_get_thread_num()].push_back(std::make_pair(i, voxel));
                    }
//              if (voxel != nullptr && voxel->state != VOXEL_STATE::FRESH) {
                }
            }
        }

        voxel_correspondences_.reserve(input_->size() * offsets.size());
        for (const auto& c : corrs) {
            voxel_correspondences_.insert(voxel_correspondences_.end(), c.begin(), c.end());
        }

        // test: check correspondences
        for (int i = 0; i < voxel_correspondences_.size(); ++i) {
            std::cout   << "Source point under Global : "
                        << trans * input_->at(voxel_correspondences_.at(i).first).getVector4fMap().template cast<double>()
                        << "matched with"
                        << voxel_correspondences_.at(i).second->mean << std::endl;
        }

        // precompute combined covariances
        voxel_mahalanobis_.resize(voxel_correspondences_.size());

#pragma omp parallel for num_threads(num_threads_) schedule(guided, 8)
        for (int i = 0; i < voxel_correspondences_.size(); i++) {
            const auto& corr = voxel_correspondences_[i];
            const auto& cov_A = source_covs_[corr.first];
            const auto& cov_B = corr.second->cov;

            Eigen::Matrix4d RCR = cov_B + trans.matrix() * cov_A * trans.matrix().transpose();
            // test
//            Eigen::Matrix4d RCR = cov_B + trans * cov_A * trans.inverse();
            RCR(3, 3) = 1.0;

            voxel_mahalanobis_[i] = RCR.inverse();
            voxel_mahalanobis_[i](3, 3) = 0.0;
        }
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::kalmanCalculate(double lambda, const RegularizationMethod regMethod,
                                                              vect3& pos, vect3& l2i_pos, SO3& rot, SO3& l2i_rot,
                                                              Eigen::Matrix<double, Eigen::Dynamic, 12> &H,
                                                              Eigen::Matrix<double, Eigen::Dynamic, 1> &z_xhat) {
        Eigen::Isometry3d T_L2I_iterate, T_L2G_iterate;
        T_L2I_iterate.setIdentity();
        T_L2G_iterate.setIdentity();

        // actually the T_L2I
        T_L2G_iterate.matrix().block<3, 3>(0 ,0) = rot.toRotationMatrix();
        T_L2G_iterate.matrix().block<3, 1>(0 ,3) = pos;

        T_L2I_iterate.matrix().block<3, 3>(0 ,0) = l2i_rot.matrix();
        T_L2I_iterate.matrix().block<3, 1>(0 ,3) = l2i_pos;

        T_L2G_iterate = T_L2G_iterate * T_L2I_iterate;

        double sqrtR = sqrt(r_);
        int covs_size = voxel_correspondences_.size();
        Eigen::Vector3d measCov(sqrtR, sqrtR, sqrtR);
        Eigen::Matrix3d R_sqrt = measCov.asDiagonal();

        H.resize(3 * covs_size, 12);
        z_xhat.resize(3 * covs_size, 1);

        for (int i = 0; i < voxel_correspondences_.size(); ++i) {
            auto ptIdx  = voxel_correspondences_[i].first;
            auto voxCores = voxel_correspondences_[i].second;

            // Under Lidar Frame
            const Eigen::Matrix4d& covJ = source_covs_[ptIdx];
            const Eigen::Vector4d& muJ = input_->at(ptIdx).getVector4fMap().template cast<double>();
            // Under Global Frame
            const Eigen::Matrix4d& covI = voxCores->cov;
            const Eigen::Vector4d& muI = voxCores->mean;

            auto muJ_IMU = T_L2I_iterate * muJ;

            // test
            Eigen::Matrix4d GcovJ = T_L2G_iterate.matrix() * covJ * T_L2G_iterate.matrix().transpose();

            std::cout << "covI: \n" << covI << std::endl;
            std::cout << "GcovJ: \n" << GcovJ << std::endl;


            Eigen::Matrix4d covSum = covI + Eigen::Matrix4d::Identity() * lambda;
            // test
//            Eigen::Matrix4d covSum = T_L2G_iterate * covJ * T_L2G_iterate.inverse()
//                                     + covI + Eigen::Matrix4d::Identity() * lambda;


            Eigen::JacobiSVD<Eigen::Matrix3d> svd(covSum.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Vector3d values;
            double det = 1.0;

            if (regMethod == RegularizationMethod::FROBENIUS){
                Eigen::Vector3d invF = svd.singularValues().array().inverse();
                det = sqrt(invF.norm());
            }
            switch (regMethod) {
                default:
                    std::cerr << "here must not be reached" << std::endl;
                    abort();
                case RegularizationMethod::PLANE:
                    values = Eigen::Vector3d(1, 1, 1e-3);
                    break;
                case RegularizationMethod::MIN_EIG:
                    values = svd.singularValues().array().max(1e-3);
                    break;
                case RegularizationMethod::NORMALIZED_MIN_EIG:
                    values = svd.singularValues() / svd.singularValues().maxCoeff();
                    values = values.array().max(1e-3);
                    break;
            }
            auto mU = svd.matrixU();
            std::cout << mU << std::endl;
            Eigen::Vector3d vecNorm = svd.matrixU().col(2);

            // region myKalman
//            Eigen::Vector3d rsqrtValues = values.array().rsqrt();                   // Gamma^(-1/2)
//            Eigen::Matrix3d fs = R_sqrt * rsqrtValues.asDiagonal() * svd.matrixU() / det; //fs = R^(1/2) * Gamma^(-1/2) * U / det
//            z_xhat.block<3, 1>(3 * i, 0) = fs * (T_L2G_iterate * muJ - muI).block<3, 1>(0, 0);
//
//            Eigen::Matrix3d muJ_IMU_skew = skewd(muJ_IMU.block<3, 1>(0, 0));
//            H.block<3, 3>(3 * i ,0) = fs;
//            H.block<3, 3>(3 * i ,3) = - fs * T_L2G_iterate.rotation().matrix() * muJ_IMU_skew;
//            H.block<3, 6>(3 * i, 6) = Eigen::Matrix<double, 3, 6>::Zero();
            // endregion

            const auto &laser_p = input_->at(ptIdx);
            Eigen::Vector3d point_this_be(laser_p.x, laser_p.y, laser_p.z);
            Eigen::Matrix3d point_be_crossmat;
            point_be_crossmat << MAT_SKEW(point_this_be);
            Eigen::Vector3d point_this = l2i_rot * point_this_be + l2i_pos;
            Eigen::Matrix3d point_crossmat;
            point_crossmat << MAT_SKEW(point_this);

            /*** get the normal vector of closest surface/corner ***/
            const Eigen::Vector3d &norm_p = svd.matrixU().col(2);
            Eigen::Vector3d norm_vec(norm_p.x(), norm_p.y(), norm_p.z());

            /*** calculate the Measuremnt Jacobian matrix H ***/
            Eigen::Vector3d C(rot.conjugate() * norm_vec);
            Eigen::Vector3d A(point_crossmat * C);

            // different from the paper, the H here is uT[I -Rp_x 0]
            H.block<1, 12>(i, 0) << norm_p.x(), norm_p.y(), norm_p.z(), VEC_F_ARRAY(
                    A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
            z_xhat(i) = abs(norm_p.transpose() * (point_this - muI.block<3, 1>(0 ,0)));
        }


        // region test
//        PointCloudSource temp;
//        Matrix4 T_calc;
//        T_calc = T_L2G_iterate.matrix().cast<float>();
//// test       NEED JUSTIFY T_calc is GUESS OR WHAT!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
//        computeTransformation(temp, T_calc);
//        T_calc = this->final_transformation_;
//        T_L2G_iterate = Eigen::Isometry3d(T_calc.template cast<double>());
//        T_L2G_iterate = T_L2G_iterate * T_L2I_iterate.inverse();
//
//        rot = T_L2G_iterate.matrix().block<3, 3>(0, 0);
//        pos = T_L2G_iterate.matrix().block<3, 1>(0, 3);
        // endregion
    }

    // create target_covs_ -> voxelmap_
    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::initTargetMap() {
        if (target_->size() == 0) {
            std::cerr << "NO target cloud FOUND" << std::endl;
            return;
        }
        covariance_pointwise(target_, *target_kdtree_, target_covs_);

        // initialize and load parameters
        voxelmap_.reset(new GaussianVoxelMapDyn<PointTarget>(voxel_resolution_, voxel_mode_));
        voxelmap_->create_voxelmap(*target_, target_covs_);
//        target_->clear();
    }

    template <typename PointSource, typename PointTarget>
    bool FastVGICP<PointSource, PointTarget>::calculateCovs() {
//        if (regularization_method_ == RegularizationMethod::NONE) {
//            covariances[i] = cov;
//        } else if (regularization_method_ == RegularizationMethod::FROBENIUS) {
//            double lambda = 1e-3;
//            Eigen::Matrix3d C = cov.block<3, 3>(0, 0).cast<double>() + lambda * Eigen::Matrix3d::Identity();
//            Eigen::Matrix3d C_inv = C.inverse();
//            covariances[i].setZero();
//            covariances[i].template block<3, 3>(0, 0) = (C_inv / C_inv.norm()).inverse();
//        } else {
//            Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
//            Eigen::Vector3d values;
//            switch (regularization_method_) {
//                default:
//                    std::cerr << "here must not be reached" << std::endl;
//                    abort();
//                case RegularizationMethod::PLANE:
//                    values = Eigen::Vector3d(1, 1, 1e-3);
//                    break;
//                case RegularizationMethod::MIN_EIG:
//                    values = svd.singularValues().array().max(1e-3);
//                    break;
//                case RegularizationMethod::NORMALIZED_MIN_EIG:
//                    values = svd.singularValues() / svd.singularValues().maxCoeff();
//                    values = values.array().max(1e-3);
//                    break;
//            }
//
//            covariances[i].setZero();
//            covariances[i].template block<3, 3>(0, 0) = svd.matrixU() * values.asDiagonal() * svd.matrixV().transpose();
//        }
        return false;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::createSourceMap() {
        sourcemap_.reset(new GaussianVoxelMapDyn<PointTarget>(voxel_resolution_, voxel_mode_));
        // check whether target_covs_ calculated.
        if (input_->size() == 0){
            std::cerr << "NO input_ FOUND" << std::endl;
            return;
        }
        covariance_pointwise(input_, *source_kdtree_, source_covs_);
//        sourcemap_->create_voxelmap(*input_, source_covs_);
    }

    /*
     * procedure includes:
     *  1. check target map exists ? continue : build target map and return;
     *  2. check input map exists ?  continue : build input map;
     *  3. transform the input cov & cloud to global coordinate by T (NOTED. don't need to build a voxel map cause T doesn't change neighborhood).
     *  4. traverse the input map, find the nearest & most similar voxel in target map following the below rules:
     *      1). voxel in target map will be fixed after updated 10(?) times
     *      2). new voxel will be shelved unless : a. updated 3(?) times. & b. no drastic change.
     *      3). odl voxel will be shelved unless : a. no updating 5(?) times. || b. continuously drastic change for 3(?) times.
     *      4). voxels out of range will be deleted immediately.
     * */
    template <typename PointSource, typename PointTarget>
    bool FastVGICP<PointSource, PointTarget>::updateTargetMap(Eigen::Isometry3d & T) {
        // transfer sourcemap_ from local coord to Global coord;
        sourcemap_->create_voxelmap(*input_, source_covs_, T);

        // test
        double t0, t1;
        t0 = omp_get_wtime();
        voxelmap_->updateTargetMap(*sourcemap_, voxel_correspondences_, num_threads_,
                                   similarity_thd, T,
                                   map_x, map_y, map_z, fresh_thd, senior_thd);
        t1 = omp_get_wtime();
        auto cost = t1 - t0;
        return true;
    }

    template <typename PointSource, typename PointTarget>
    void FastVGICP<PointSource, PointTarget>::updateCorrespondences(Eigen::Isometry3d& T) {
        update_correspondences(T);
    }


    template <typename PointSource, typename PointTarget>
    double FastVGICP<PointSource, PointTarget>::linearize(const Eigen::Isometry3d& trans, Eigen::Matrix<double, 6, 6>* H, Eigen::Matrix<double, 6, 1>* b) {
        if (voxelmap_ == nullptr) {
            std::cerr << "No Local Map Found!!" << std::endl;
            if (voxelmap_->voxels_.empty())
                std::cerr << "No Local MAp Found!!" << std::endl;
            return 0.0;
        }

        // trans is guess
        update_correspondences(trans);

        double sum_errors = 0.0;
        std::vector<Eigen::Matrix<double, 6, 6>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6>>> Hs(num_threads_);
        std::vector<Eigen::Matrix<double, 6, 1>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 1>>> bs(num_threads_);
        for (int i = 0; i < num_threads_; i++) {
            Hs[i].setZero();
            bs[i].setZero();
        }

#pragma omp parallel for num_threads(num_threads_) reduction(+ : sum_errors) schedule(guided, 8)
        for (int i = 0; i < voxel_correspondences_.size(); i++) {
            const auto& corr = voxel_correspondences_[i];
            auto target_voxel = corr.second;

            const Eigen::Vector4d mean_A = input_->at(corr.first).getVector4fMap().template cast<double>();
            const auto& cov_A = source_covs_[corr.first];

            const Eigen::Vector4d mean_B = corr.second->mean;
            const auto& cov_B = corr.second->cov;

            const Eigen::Vector4d transed_mean_A = trans * mean_A;
            const Eigen::Vector4d error = mean_B - transed_mean_A;

            double w = std::sqrt(target_voxel->num_points);
            if (target_voxel->type == VOXEL_TYPE::WALL )
                w = w * wall_coef;
            else if (target_voxel->type == VOXEL_TYPE::POLE)
                w = w * pole_coef;
            else if (target_voxel->type == VOXEL_TYPE::GROUND)
                w = w * gnd_coef;
            sum_errors += w * error.transpose() * voxel_mahalanobis_[i] * error;

            if (H == nullptr || b == nullptr) {
                continue;
            }

            Eigen::Matrix<double, 4, 6> dtdx0 = Eigen::Matrix<double, 4, 6>::Zero();
            dtdx0.block<3, 3>(0, 0) = skewd(transed_mean_A.head<3>());
            dtdx0.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();

            Eigen::Matrix<double, 4, 6> jlossexp = dtdx0;


            Eigen::Matrix<double, 6, 6> Hi = w * jlossexp.transpose() * voxel_mahalanobis_[i] * jlossexp;
            Eigen::Matrix<double, 6, 1> bi = w * jlossexp.transpose() * voxel_mahalanobis_[i] * error;

            int thread_num = omp_get_thread_num();
            Hs[thread_num] += Hi;
            bs[thread_num] += bi;
        }

        if (H && b) {
            H->setZero();
            b->setZero();
            for (int i = 0; i < num_threads_; i++) {
                (*H) += Hs[i];
                (*b) += bs[i];
            }
        }

        return sum_errors;
    }

    template <typename PointSource, typename PointTarget>
    double FastVGICP<PointSource, PointTarget>::compute_error(const Eigen::Isometry3d& trans) {
        double sum_errors = 0.0;
#pragma omp parallel for num_threads(num_threads_) reduction(+ : sum_errors)
        for (int i = 0; i < voxel_correspondences_.size(); i++) {
            const auto& corr = voxel_correspondences_[i];
            auto target_voxel = corr.second;

            const Eigen::Vector4d mean_A = input_->at(corr.first).getVector4fMap().template cast<double>();
            const auto& cov_A = source_covs_[corr.first];

            const Eigen::Vector4d mean_B = corr.second->mean;
            const auto& cov_B = corr.second->cov;

            const Eigen::Vector4d transed_mean_A = trans * mean_A;
            const Eigen::Vector4d error = mean_B - transed_mean_A;


            double w = std::sqrt(target_voxel->num_points);
            if (target_voxel->type == VOXEL_TYPE::WALL || target_voxel->type == VOXEL_TYPE::GROUND)
                w = w * wall_coef;
            else if (target_voxel->type == VOXEL_TYPE::POLE)
                w = w * pole_coef;
            sum_errors += w * error.transpose() * voxel_mahalanobis_[i] * error;
        }

        return sum_errors;
    }

    template <typename PointSource, typename PointTarget>
    template <typename PointT>
    bool FastVGICP<PointSource, PointTarget>::covariance_pointwise(
            const typename pcl::PointCloud<PointT>::ConstPtr &cloud, pcl::KdTreeFLANN<PointT> &kdtree,
            std::vector<Eigen::Matrix4d, Eigen::aligned_allocator<Eigen::Matrix4d>> &covariances) {
        if (kdtree.getInputCloud() != cloud) {
            kdtree.setInputCloud(cloud);
        }
//        auto pt = kdtree.getInputCloud();
        covariances.resize(cloud->size());

#pragma omp parallel for num_threads(num_threads_) schedule(guided, 8)
        for (int i = 0; i < cloud->size(); i++) {
            std::vector<int> k_indices;
            std::vector<float> k_sq_distances;
            kdtree.nearestKSearch(cloud->at(i), k_correspondences_, k_indices, k_sq_distances);

            Eigen::Matrix<double, 4, -1> neighbors(4, k_correspondences_);
            for (int j = 0; j < k_indices.size(); j++) {
                neighbors.col(j) = cloud->at(k_indices[j]).getVector4fMap().template cast<double>();
            }

            neighbors.colwise() -= neighbors.rowwise().mean().eval();
            Eigen::Matrix4d cov = neighbors * neighbors.transpose() / k_correspondences_;

            if (regularization_method_ == RegularizationMethod::NONE) {
                covariances[i] = cov;
            } else if (regularization_method_ == RegularizationMethod::FROBENIUS) {
                double lambda = 1e-3;
                Eigen::Matrix3d C = cov.block<3, 3>(0, 0).cast<double>() + lambda * Eigen::Matrix3d::Identity();
                Eigen::Matrix3d C_inv = C.inverse();
                covariances[i].setZero();
                covariances[i].template block<3, 3>(0, 0) = (C_inv / C_inv.norm()).inverse();
            } else {
                Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Vector3d values;

                switch (regularization_method_) {
                    default:
                        std::cerr << "here must not be reached" << std::endl;
                        abort();
                    case RegularizationMethod::PLANE:
                        values = Eigen::Vector3d(1, 1, 1e-3);
                        break;
                    case RegularizationMethod::MIN_EIG:
                        values = svd.singularValues().array().max(1e-3);
                        break;
                    case RegularizationMethod::NORMALIZED_MIN_EIG:
                        values = svd.singularValues() / svd.singularValues().maxCoeff();
                        values = values.array().max(1e-3);
                        break;
                }
                covariances[i].setZero();
                // test
//                covariances[i].template block<3, 3>(0, 0) = U * values.asDiagonal() * U.transpose();
                covariances[i].template block<3, 3>(0, 0) = svd.matrixU() * values.asDiagonal() * svd.matrixV().transpose();
            }
        }

        return true;
    }


}  // namespace fast_gicp

#endif
