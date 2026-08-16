#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <vector>

#include <gnss_comm/gnss_utility.hpp>

namespace ligo
{
struct GlobalAlignmentResult
{
  Eigen::Matrix3d ecef_from_local = Eigen::Matrix3d::Identity();
  Eigen::Vector3d anchor_ecef = Eigen::Vector3d::Zero();
  double yaw_rad = 0.0;
  double rmse_m = std::numeric_limits<double>::infinity();
  // Maximum horizontal separation between any two trajectory points.
  double displacement_m = 0.0;
  double traveled_distance_m = 0.0;
};

// Gravity already fixes roll and pitch in the local estimator. Fit only the
// remaining yaw in the tangent ENU plane, then compose it with the physical
// ENU-to-ECEF basis. This prevents noisy GNSS positions from tilting the map.
inline bool estimateYawOnlyGlobalAlignment(
    const std::vector<Eigen::Vector3d> &local_positions,
    const std::vector<Eigen::Vector3d> &ecef_positions,
    double minimum_displacement_m,
    double maximum_rmse_m,
    GlobalAlignmentResult &result)
{
  if (local_positions.size() != ecef_positions.size() ||
      local_positions.size() < 3)
    return false;
  for (size_t index = 0; index < local_positions.size(); ++index)
    if (!local_positions[index].allFinite() ||
        !ecef_positions[index].allFinite())
      return false;

  result.displacement_m = 0.0;
  result.traveled_distance_m = 0.0;
  for (size_t index = 1; index < local_positions.size(); ++index)
  {
    result.traveled_distance_m +=
        (local_positions[index] - local_positions[index - 1]).head<2>().norm();
    for (size_t previous = 0; previous < index; ++previous)
      result.displacement_m = std::max(
          result.displacement_m,
          (local_positions[index] - local_positions[previous]).head<2>().norm());
  }
  // Span rejects a stationary trajectory containing only small jitter, while
  // traveled distance makes the intended motion requirement explicit. Unlike
  // an endpoint check, both metrics remain meaningful when a trajectory loops
  // back toward its starting point.
  if (result.displacement_m < minimum_displacement_m ||
      result.traveled_distance_m < minimum_displacement_m)
    return false;

  Eigen::Vector3d local_mean = Eigen::Vector3d::Zero();
  Eigen::Vector3d ecef_mean = Eigen::Vector3d::Zero();
  for (size_t index = 0; index < local_positions.size(); ++index)
  {
    local_mean += local_positions[index];
    ecef_mean += ecef_positions[index];
  }
  local_mean /= static_cast<double>(local_positions.size());
  ecef_mean /= static_cast<double>(ecef_positions.size());

  const Eigen::Matrix3d ecef_from_enu = gnss_comm::ecef2rotation(ecef_mean);
  Eigen::Matrix2d cross_covariance = Eigen::Matrix2d::Zero();
  for (size_t index = 0; index < local_positions.size(); ++index)
  {
    const Eigen::Vector2d local =
        (local_positions[index] - local_mean).head<2>();
    const Eigen::Vector2d enu =
        (ecef_from_enu.transpose() * (ecef_positions[index] - ecef_mean)).head<2>();
    cross_covariance += local * enu.transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix2d> svd(
      cross_covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix2d enu_from_local_xy = svd.matrixV() * svd.matrixU().transpose();
  if (enu_from_local_xy.determinant() < 0.0)
  {
    Eigen::Matrix2d correction = Eigen::Matrix2d::Identity();
    correction(1, 1) = -1.0;
    enu_from_local_xy =
        svd.matrixV() * correction * svd.matrixU().transpose();
  }
  result.yaw_rad = std::atan2(enu_from_local_xy(1, 0),
                              enu_from_local_xy(0, 0));
  result.ecef_from_local =
      ecef_from_enu * Eigen::AngleAxisd(result.yaw_rad,
                                        Eigen::Vector3d::UnitZ()).matrix();
  result.anchor_ecef = ecef_mean - result.ecef_from_local * local_mean;

  double squared_error = 0.0;
  for (size_t index = 0; index < local_positions.size(); ++index)
  {
    const Eigen::Vector3d residual =
        result.anchor_ecef + result.ecef_from_local * local_positions[index] -
        ecef_positions[index];
    squared_error += residual.squaredNorm();
  }
  result.rmse_m =
      std::sqrt(squared_error / static_cast<double>(local_positions.size()));
  return std::isfinite(result.rmse_m) && result.rmse_m <= maximum_rmse_m;
}
}  // namespace ligo
