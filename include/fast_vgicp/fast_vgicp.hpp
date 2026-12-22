#ifndef FAST_GICP_FAST_VGICP_HPP
#define FAST_GICP_FAST_VGICP_HPP

#include <unordered_map>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/search/kdtree.h>
#include <pcl/registration/registration.h>

#include "fast_vgicp/gicp_settings.hpp"
#include "fast_vgicp/fast_vgicp_voxel.hpp"
#include "fast_vgicp/fast_gicp.hpp"

#include "use-ikfom.hpp"

namespace fast_gicp {

/**
 * @brief Fast Voxelized GICP algorithm boosted with OpenMP
 */
    template<typename PointSource, typename PointTarget>
    class FastVGICP : public FastGICP<PointSource, PointTarget> {
    public:
        using Scalar = float;
        using Matrix4 = typename pcl::Registration<PointSource, PointTarget, Scalar>::Matrix4;

        using PointCloudSource = typename pcl::Registration<PointSource, PointTarget, Scalar>::PointCloudSource;
        using PointCloudSourcePtr = typename PointCloudSource::Ptr;
        using PointCloudSourceConstPtr = typename PointCloudSource::ConstPtr;

        using PointCloudTarget = typename pcl::Registration<PointSource, PointTarget, Scalar>::PointCloudTarget;
        using PointCloudTargetPtr = typename PointCloudTarget::Ptr;
        using PointCloudTargetConstPtr = typename PointCloudTarget::ConstPtr;

#if PCL_VERSION >= PCL_VERSION_CALC(1, 10, 0)
        using Ptr = pcl::shared_ptr<FastVGICP<PointSource, PointTarget>>;
        using ConstPtr = pcl::shared_ptr<const FastVGICP<PointSource, PointTarget>>;
#else
        using Ptr = boost::shared_ptr<FastVGICP<PointSource, PointTarget>>;
  using ConstPtr = boost::shared_ptr<const FastVGICP<PointSource, PointTarget>>;
#endif

    protected:
        using pcl::Registration<PointSource, PointTarget, Scalar>::input_;
        using pcl::Registration<PointSource, PointTarget, Scalar>::target_;

        using FastGICP<PointSource, PointTarget>::num_threads_;
        using FastGICP<PointSource, PointTarget>::source_kdtree_;
        using FastGICP<PointSource, PointTarget>::target_kdtree_;
        using FastGICP<PointSource, PointTarget>::source_covs_;
        using FastGICP<PointSource, PointTarget>::target_covs_;
        using FastGICP<PointSource, PointTarget>::k_correspondences_;
        using FastGICP<PointSource, PointTarget>::regularization_method_;

    public:
        FastVGICP();
        virtual ~FastVGICP() override;

        void setResolution(double resolution);
        void setVoxelAccumulationMode(VoxelAccumulationMode mode);
        void setNeighborSearchMethod(NeighborSearchMethod method);
        void setMeasureNoise(double r);
        void setMapBound(double x, double y, double z);
        void setFreNSenThd(int fresh, int senior);
        void setSimilarity(double similarity);
        void setOptCoeff(double wall, double ground, double pole);

        double similarity(const Eigen::Matrix4d& cov1, const Eigen::Matrix4d& cov2);

        void initTargetMap();
        void createSourceMap();
        bool updateTargetMap(Eigen::Isometry3d& T);
        bool createSTMaps();
        bool calculateCovs();
        void updateCorrespondences(Eigen::Isometry3d& T);
        void kalmanCalculate(   double lambda, const RegularizationMethod regMethod,
                                vect3& pos, vect3& l2i_pos, SO3& rot, SO3& l2i_rot,
                                Eigen::Matrix<double, Eigen::Dynamic, 12>& H,
                                Eigen::Matrix<double, Eigen::Dynamic, 1>& z_xhat);

        virtual void swapSourceAndTarget() override;
        virtual void setInputTarget(const PointCloudTargetConstPtr& cloud) override;

    protected:
        virtual void computeTransformation(PointCloudSource& output, const Matrix4& guess) override;
        virtual void update_correspondences(const Eigen::Isometry3d& trans) override;
        virtual double linearize(const Eigen::Isometry3d& trans, Eigen::Matrix<double, 6, 6>* H = nullptr, Eigen::Matrix<double, 6, 1>* b = nullptr) override;
        virtual double compute_error(const Eigen::Isometry3d& trans) override;

    protected:
        template<typename PointT>
        bool covariance_pointwise(const typename pcl::PointCloud<PointT>::ConstPtr& cloud, pcl::KdTreeFLANN<PointT>& kdtree, std::vector<Eigen::Matrix4d, Eigen::aligned_allocator<Eigen::Matrix4d>>& covariances);

    public:
        std::unique_ptr<GaussianVoxelMapDyn<PointTarget>> voxelmap_;
        std::unique_ptr<GaussianVoxelMapDyn<PointTarget>> globalmap_;
        std::unique_ptr<GaussianVoxelMapDyn<PointSource>> sourcemap_;

        Eigen::Isometry3d predict_;
    protected:

        // parameters
        double voxel_resolution_;
        NeighborSearchMethod search_method_;
        VoxelAccumulationMode voxel_mode_;
        RegularizationMethod regularizationMethod;

        double map_x, map_y, map_z;
        double similarity_thd;
        double r_;
        double wall_coef, gnd_coef, pole_coef;
        int fresh_thd, senior_thd;

        std::vector<std::pair<int, GaussianVoxelDyn::Ptr>> voxel_correspondences_;

        std::vector<Eigen::Matrix4d, Eigen::aligned_allocator<Eigen::Matrix4d>> voxel_mahalanobis_;

    };
}  // namespace fast_gicp

#endif
