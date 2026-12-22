//
// Created by xingyu on 5/12/22.
//

#ifndef VOXEL_HANDLER_POINTTYPE_H
#define VOXEL_HANDLER_POINTTYPE_H

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>

struct PointXYZILNormal
{
    PCL_ADD_POINT4D
    PCL_ADD_INTENSITY;
    PCL_ADD_NORMAL4D;
    std::uint8_t label;
    float curvature;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

POINT_CLOUD_REGISTER_POINT_STRUCT (PointXYZILNormal,
                                   (float, x, x) (float, y, y)
                                           (float, z, z) (float, intensity, intensity)
                                           (float, curvature, curvature) (float, normal_x, normal_x)
                                           (float, normal_y, normal_y) (float, normal_z, normal_z)
                                           (std::uint8_t, label, label)
)

typedef PointXYZILNormal  VPType;


#endif //VOXEL_HANDLER_POINTTYPE_H
