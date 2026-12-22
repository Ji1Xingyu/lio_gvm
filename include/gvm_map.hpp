#ifndef GVM_MAP_HPP
#define GVM_MAP_HPP

#include <cmath>
#include <memory>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <omp.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>

#include "nanoflann.hpp"

namespace gvm {

struct Config {
    double voxel_size = 1.0;
    int knn = 20;
    double knn_max_dist = 2.0;
    double eig_floor = 1e-3;
    int cov_reg = 0;
    double norm_floor = 1e-3;
    double sim_thd = 0.7;
    double alpha = 1e-6;
    double lambda_min = 1e-4;
    int lam_mode = 1;
    bool use_sim_weight = true;
    int nb_mode = 7;
    int nb_select = 0;
    int cov_mode = 0;
    double m_cap = 0;
    double max_normal_err = 0;
    double row_min_w = 0;
    double robust_sigma = 0;
    bool fast_select = false;
    int knn_backend = 0;
    int res_stride = 1;
    int min_pts = 1;
    int num_threads = 8;
};

struct Gaussian {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d mu = Eigen::Vector3d::Zero();
    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
    double det = 0;
};
using GaussianVec = std::vector<Gaussian, Eigen::aligned_allocator<Gaussian>>;

struct Voxel {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d mu = Eigen::Vector3d::Zero();
    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
    double det = 0;
    double M = 0;
};

struct Key {
    int x, y, z;
    bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        return ((size_t)(k.x) * 73856093u) ^ ((size_t)(k.y) * 19349669u) ^ ((size_t)(k.z) * 83492791u);
    }
};

class VoxelTable {
public:
    VoxelTable() { rehash(1 << 16); }
    size_t size() const { return vox_.size(); }
    const Voxel* find(const Key& k) const {
        size_t h = KeyHash()(k) & mask_;
        while (true) {
            const int32_t id = slot_[h];
            if (id < 0) return nullptr;
            if (keys_[id] == k) return &vox_[id];
            h = (h + 1) & mask_;
        }
    }
    Voxel* find(const Key& k) { return const_cast<Voxel*>(static_cast<const VoxelTable*>(this)->find(k)); }
    void emplace(const Key& k, const Voxel& v) {
        if ((vox_.size() + 1) * 2 > slot_.size()) rehash(slot_.size() * 2);
        keys_.push_back(k);
        vox_.push_back(v);
        place(k, (int32_t)vox_.size() - 1);
    }
    size_t bytes() const {
        return vox_.capacity() * sizeof(Voxel) + keys_.capacity() * sizeof(Key) + slot_.capacity() * sizeof(int32_t);
    }

private:
    void place(const Key& k, int32_t id) {
        size_t h = KeyHash()(k) & mask_;
        while (slot_[h] >= 0) h = (h + 1) & mask_;
        slot_[h] = id;
    }
    void rehash(size_t n) {
        slot_.assign(n, -1);
        mask_ = n - 1;
        for (size_t i = 0; i < keys_.size(); ++i) place(keys_[i], (int32_t)i);
    }
    std::vector<int32_t> slot_;
    std::vector<Key> keys_;
    std::vector<Voxel, Eigen::aligned_allocator<Voxel>> vox_;
    size_t mask_ = 0;
};

struct Row {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    int idx;
    Eigen::Vector3d n;
    double r;
};
using RowVec = std::vector<Row, Eigen::aligned_allocator<Row>>;

struct Stats {
    size_t pairs = 0, candidates = 0;
    double sum_s = 0, sum_sq = 0;
};

template <typename PointT>
struct CloudAdaptor {
    const pcl::PointCloud<PointT>& c;
    size_t kdtree_get_point_count() const { return c.points.size(); }
    float kdtree_get_pt(const size_t i, const size_t d) const { return c.points[i].data[d]; }
    template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
};

inline double g_t_build = 0;

template <typename PointT>
void fitGaussians(const typename pcl::PointCloud<PointT>::ConstPtr& cloud,
                  const typename pcl::PointCloud<PointT>::ConstPtr& queries, const Config& cfg,
                  GaussianVec& out) {
    out.clear();
    const int k = cfg.knn;
    if ((int)cloud->size() < k) return;
    const double t_build0 = omp_get_wtime();
    using Adaptor = CloudAdaptor<PointT>;
    Adaptor adaptor{*cloud};
    using NanoTree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Adaptor>, Adaptor, 3, uint32_t>;
    std::unique_ptr<NanoTree> ntree;
    pcl::KdTreeFLANN<PointT> tree;
    if (cfg.knn_backend == 1)
        ntree.reset(new NanoTree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(
                                                 10, nanoflann::KDTreeSingleIndexAdaptorFlags::None, cfg.num_threads)));
    else
        tree.setInputCloud(cloud);
    g_t_build = omp_get_wtime() - t_build0;
    const int n = queries->size();
    GaussianVec all(n);
    std::vector<char> ok(n, 0);
    const float max_sq = cfg.knn_max_dist * cfg.knn_max_dist;
#pragma omp parallel for num_threads(cfg.num_threads) schedule(guided, 64)
    for (int i = 0; i < n; ++i) {
        std::vector<int> idx(k);
        std::vector<float> sq(k);
        if (ntree) {
            static_assert(sizeof(int) == sizeof(uint32_t), "index type");
            if ((int)ntree->knnSearch(queries->points[i].data, k, reinterpret_cast<uint32_t*>(idx.data()), sq.data()) < k) continue;
        } else if (tree.nearestKSearch(queries->points[i], k, idx, sq) < k) continue;
        if (sq[k - 1] > max_sq) continue;
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        Eigen::Matrix3d mm = Eigen::Matrix3d::Zero();
        for (int j = 0; j < k; ++j) {
            const Eigen::Vector3d p = cloud->points[idx[j]].getVector3fMap().template cast<double>();
            mean += p;
            mm += p * p.transpose();
        }
        mean /= k;
        Eigen::Matrix3d cov = mm / k - mean * mean.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
        Eigen::Vector3d ev = es.eigenvalues();
        if (cfg.cov_reg == 1)
            ev = (ev / std::max(ev(2), 1e-12)).cwiseMax(cfg.norm_floor);
        else if (cfg.cov_reg == 2)
            ev = Eigen::Vector3d(cfg.norm_floor, 1.0, 1.0);
        else
            ev = ev.cwiseMax(cfg.eig_floor);
        Gaussian& g = all[i];
        g.mu = queries->points[i].getVector3fMap().template cast<double>();
        g.C = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
        g.det = ev.prod();
        ok[i] = 1;
    }
    out.reserve(n);
    for (int i = 0; i < n; ++i)
        if (ok[i]) out.push_back(all[i]);
}

class Map {
public:
    explicit Map(const Config& cfg) : cfg_(cfg), inv_res_(1.0 / cfg.voxel_size) {
        offsets_.push_back({0, 0, 0});
        if (cfg.nb_mode == 7) {
            const int d[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
            for (auto& o : d) offsets_.push_back({o[0], o[1], o[2]});
        } else if (cfg.nb_mode == 27) {
            for (int x = -1; x <= 1; ++x)
                for (int y = -1; y <= 1; ++y)
                    for (int z = -1; z <= 1; ++z)
                        if (x || y || z) offsets_.push_back({x, y, z});
        }
    }

    size_t size() const { return voxels_.size(); }

    Key key(const Eigen::Vector3d& p) const {
        return {(int)std::floor(p.x() * inv_res_), (int)std::floor(p.y() * inv_res_),
                (int)std::floor(p.z() * inv_res_)};
    }

    void associate(const GaussianVec& scan, const Eigen::Matrix3d& R, const Eigen::Vector3d& t, RowVec& rows,
                   Stats& st) const {
        const int nt = std::max(1, cfg_.num_threads);
        std::vector<RowVec> tl(nt);
        std::vector<Stats> ts(nt);
        const int n = scan.size();
        const int stride = std::max(1, cfg_.res_stride);
        const bool fast_select = cfg_.fast_select && cfg_.nb_select == 2 && cfg_.max_normal_err <= 0;
#pragma omp parallel num_threads(nt)
        {
        RowVec lrows;
        Stats ls;
        lrows.reserve(3 * n / (nt * stride) + 64);
#pragma omp for schedule(guided, 64) nowait
        for (int i = 0; i < n; i += stride) {
            const Gaussian& g = scan[i];
            const Eigen::Vector3d mu = R * g.mu + t;
            const Eigen::Matrix3d C = R * g.C * R.transpose();
            const Key k0 = key(mu);
            Row best[3];
            int best_n = 0;
            double best_score = -1e300, best_s = 0;
            const Voxel* winner = nullptr;
            if (fast_select) {
                double best_m = 1e300;
                for (const Key& o : offsets_) {
                    const Voxel* vp = voxels_.find({k0.x + o.x, k0.y + o.y, k0.z + o.z});
                    if (!vp) continue;
                    ls.candidates++;
                    const double det_avg = (0.5 * (C + vp->C)).determinant();
                    const double s = std::sqrt(std::sqrt(g.det * vp->det) / det_avg);
                    if (!(s >= cfg_.sim_thd)) continue;
                    const Eigen::Vector3d e = mu - vp->mu;
                    Eigen::Matrix3d S = C + vp->C;
                    S.diagonal().array() += cfg_.alpha;
                    const double m = e.dot(S.inverse() * e);
                    if (m < best_m) { best_m = m; winner = vp; }
                }
                if (!winner) continue;
            }
            const size_t n_off = fast_select ? 1 : offsets_.size();
            for (size_t oi = 0; oi < n_off; ++oi) {
                const Key& o = offsets_[oi];
                const Voxel* vp = fast_select ? winner : voxels_.find({k0.x + o.x, k0.y + o.y, k0.z + o.z});
                if (!vp) continue;
                const Voxel& v = *vp;
                if (!fast_select) ls.candidates++;
                const double det_avg = (0.5 * (C + v.C)).determinant();
                const double s = std::sqrt(std::sqrt(g.det * v.det) / det_avg);
                if (!(s >= cfg_.sim_thd)) continue;

                const Eigen::Vector3d e = mu - v.mu;
                Eigen::Matrix3d S = C + v.C;
                S.diagonal().array() += cfg_.alpha;
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(S);
                const Eigen::Matrix3d& Q = es.eigenvectors();
                Eigen::Vector3d lam = es.eigenvalues().cwiseInverse();
                if (cfg_.max_normal_err > 0 && std::abs(Q.col(0).dot(e)) > cfg_.max_normal_err) continue;
                double maha = 0;
                for (int a = 0; a < 3; ++a) { const double q = Q.col(a).dot(e); maha += q * q * lam(a); }
                if (cfg_.lam_mode == 1) {
                    const Eigen::Vector3d cv = (es.eigenvalues() / es.eigenvalues().sum()).cwiseMax(cfg_.lambda_min);
                    lam = cv.cwiseInverse();
                } else if (cfg_.lam_mode == 2) {
                    const Eigen::Vector3d cv = (es.eigenvalues() / es.eigenvalues().maxCoeff()).cwiseMax(cfg_.lambda_min);
                    lam = cv.cwiseInverse();
                } else {
                    lam /= lam.sum();
                    lam = lam.cwiseMax(cfg_.lambda_min);
                }

                double rw = 1.0;
                if (cfg_.robust_sigma > 0) {
                    double E = 0;
                    for (int a = 0; a < 3; ++a) { const double q = Q.col(a).dot(e); E += q * q * lam(a); }
                    const double s2 = cfg_.robust_sigma * cfg_.robust_sigma;
                    rw = std::sqrt(s2 / (E + s2));
                }
                Row cur[3];
                int cur_n = 0;
                for (int a = 0; a < 3; ++a) {
                    const double w = rw * (cfg_.use_sim_weight ? s : 1.0) * std::sqrt(lam(a));
                    if (w < cfg_.row_min_w) continue;
                    Row& row = cur[cur_n++];
                    row.idx = i;
                    row.n = w * Q.col(a);
                    row.r = row.n.dot(e);
                }
                if (cfg_.nb_select == 0) {
                    ls.pairs++;
                    ls.sum_s += s;
                    for (int a = 0; a < cur_n; ++a) { ls.sum_sq += cur[a].r * cur[a].r; lrows.push_back(cur[a]); }
                } else {
                    const double score = cfg_.nb_select == 1 ? s : -maha;
                    if (score > best_score) {
                        best_score = score; best_s = s; best_n = cur_n;
                        for (int a = 0; a < cur_n; ++a) best[a] = cur[a];
                    }
                }
            }
            if (cfg_.nb_select != 0 && best_score > -1e299) {
                ls.pairs++;
                ls.sum_s += best_s;
                for (int a = 0; a < best_n; ++a) { ls.sum_sq += best[a].r * best[a].r; lrows.push_back(best[a]); }
            }
        }
        const int tid = omp_get_thread_num();
        tl[tid].swap(lrows);
        ts[tid] = ls;
        }
        rows.clear();
        st = Stats();
        for (int i = 0; i < nt; ++i) {
            rows.insert(rows.end(), tl[i].begin(), tl[i].end());
            st.pairs += ts[i].pairs;
            st.candidates += ts[i].candidates;
            st.sum_s += ts[i].sum_s;
            st.sum_sq += ts[i].sum_sq;
        }
    }

    void update(const GaussianVec& scan, const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
        struct Acc {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            Eigen::Vector3d mu = Eigen::Vector3d::Zero();
            Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d mm = Eigen::Matrix3d::Zero();
            int n = 0;
        };
        std::unordered_map<Key, Acc, KeyHash, std::equal_to<Key>,
                           Eigen::aligned_allocator<std::pair<const Key, Acc>>> tmp;
        tmp.reserve(scan.size());
        for (const Gaussian& g : scan) {
            const Eigen::Vector3d mu = R * g.mu + t;
            Acc& a = tmp[key(mu)];
            a.mu += mu;
            a.C += R * g.C * R.transpose();
            if (cfg_.cov_mode == 1) a.mm += mu * mu.transpose();
            a.n++;
        }
        for (auto& kv : tmp) {
            Acc& a = kv.second;
            if (a.n < cfg_.min_pts) continue;
            const double N = a.n;
            const Eigen::Vector3d mu_bar = a.mu / N;
            Eigen::Matrix3d C_bar = a.C / N;
            if (cfg_.cov_mode == 1) C_bar += a.mm / N - mu_bar * mu_bar.transpose();
            Voxel* vp = voxels_.find(kv.first);
            if (!vp) {
                Voxel v;
                v.mu = mu_bar;
                v.C = C_bar;
                v.M = N;
                v.det = C_bar.determinant();
                voxels_.emplace(kv.first, v);
            } else {
                Voxel& v = *vp;
                const double M = v.M;
                if (cfg_.cov_mode == 1) {
                    const Eigen::Vector3d mu_new = (M * v.mu + N * mu_bar) / (M + N);
                    const Eigen::Vector3d d1 = v.mu - mu_new, d2 = mu_bar - mu_new;
                    v.C = (M * (v.C + d1 * d1.transpose()) + N * (C_bar + d2 * d2.transpose())) / (M + N);
                    v.mu = mu_new;
                } else {
                    v.mu = (M * v.mu + N * mu_bar) / (M + N);
                    v.C = (M * v.C + N * C_bar) / (M + N);
                }
                v.M = cfg_.m_cap > 0 ? std::min(M + N, cfg_.m_cap) : std::max(M, N);
                v.det = v.C.determinant();
            }
        }
    }

private:
    Config cfg_;
    double inv_res_;
    std::vector<Key> offsets_;
    VoxelTable voxels_;

public:
    size_t bytes() const { return voxels_.bytes(); }
};

}

#endif
