#ifndef FAST_GICP_GICP_SETTINGS_HPP
#define FAST_GICP_GICP_SETTINGS_HPP

namespace fast_gicp {

    enum class VOXEL_STATE {FRESH = 0, SENIOR = 1, FIXED, END_OF_STATE};

    enum class VOXEL_TYPE {POLE = 0, WALL = 1, GROUND = 2, OTHERS};

    enum class VOXEL_GEO {LINE = 0, PLANE = 1, GROUND, OTHERS};

    enum class RegularizationMethod { NONE = 0, MIN_EIG = 1, NORMALIZED_MIN_EIG, PLANE, FROBENIUS };

    enum class NeighborSearchMethod { DIRECT27 = 0, DIRECT7 = 1, DIRECT1, /* supported on only VGICP_CUDA */ DIRECT_RADIUS };

    enum class VoxelAccumulationMode { ADDITIVE = 0, ADDITIVE_WEIGHTED = 1, MULTIPLICATIVE };
}

#endif