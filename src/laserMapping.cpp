/*
 * BSD 3-Clause License

 *  Copyright (c) 2025, Dongjiao He
 *  All rights reserved.
 *
 *  Author: Dongjiao HE <hdj65822@connect.hku.hk>
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Universitaet Bremen nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 */

// #include <so3_math.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <std_msgs/ColorRGBA.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <iomanip>
#include <map>
#include <sstream>
#include <unordered_set>
#include "li_initialization.h"
#include <malloc.h>
// #include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include "chi-square.h"
#include "RtkSignalUtils.h"
// #include <ros/console.h>


#define PUBFRAME_PERIOD     (20)

const float MOV_THRESHOLD = 1.5f;

string root_dir = ROOT_DIR;

int time_log_counter = 0; 

bool init_map = false, flg_first_scan = true;
std::vector<ObsPtr> gnss_cur;
Eigen::Vector3d first_pvt_anc, first_lla_anc;
Eigen::Vector3d first_pvt_used, first_lla_used;

// Optional file-based ground truth retained independently from receiver PVT.
// Each sample is [GPST seconds, ECEF x, ECEF y, ECEF z].
std::vector<Eigen::Vector4d> gt_ecef_samples;

bool  flg_reset = false, flg_exit = false;

//surf feature in map
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body_space(new PointCloudXYZI());
PointCloudXYZI::Ptr init_feats_world(new PointCloudXYZI());
std::deque<PointCloudXYZI::Ptr> depth_feats_world;
pcl::VoxelGrid<PointType> downSizeFilterSurf;

V3D euler_cur;

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::PoseStamped msg_body_pose;

enum class SatelliteMarkerStage
{
    Raw,
    Valid,
    RtkCandidate
};

struct VisualizedSatellite
{
    GNSSProcess::RtkSatelliteDirection direction;
    SatelliteMarkerStage stage = SatelliteMarkerStage::Raw;
};

struct SatelliteObstruction
{
    bool blocked = false;
    double peak_density = 0.0;
    std::vector<geometry_msgs::Point> blocking_points;
};

/**
 * Test the finite RViz line-of-sight segment against the accumulated LiDAR
 * map. Points are selected from a cylinder and accumulated in axial bins so
 * an isolated return does not classify a satellite as obstructed.
 */
SatelliteObstruction detectSatelliteObstruction(
    const IVoxType &map, const Eigen::Vector3d &origin,
    const Eigen::Vector3d &unit_direction, double length, double radius,
    double bin_length, double min_range, double density_threshold,
    bool collect_blocking_points = true)
{
    SatelliteObstruction result;
    if (length <= 0.0 || radius <= 0.0 || bin_length <= 0.0 ||
        density_threshold <= 0.0 || map.grids_map_.empty()) return result;

    const Eigen::Vector3d direction = unit_direction.normalized();
    if (!direction.allFinite()) return result;
    const double first_range = std::max(0.0, min_range);
    if (first_range >= length) return result;

    const size_t bin_count = static_cast<size_t>(
        std::ceil((length - first_range) / bin_length));
    std::vector<size_t> counts(bin_count, 0);
    std::vector<size_t> required_counts(bin_count, 1);
    std::vector<std::vector<geometry_msgs::Point>> points_by_bin;
    if (collect_blocking_points) points_by_bin.resize(bin_count);
    for (size_t i = 0; i < bin_count; ++i)
    {
        const double remaining = length - first_range - i * bin_length;
        const double volume = M_PI * radius * radius *
            std::min(bin_length, remaining);
        required_counts[i] = static_cast<size_t>(
            std::max(1.0, std::ceil(density_threshold * volume)));
    }
    std::unordered_set<IVoxType::KeyType, faster_lio::hash_vec<3>>
        visited_grids;
    const double grid_resolution = std::max(
        1.0e-3, static_cast<double>(ivox_options_.resolution_));
    const int grid_radius = static_cast<int>(std::ceil(radius / grid_resolution)) + 1;
    const double sample_step = std::max(0.5 * grid_resolution, radius);
    const size_t samples = static_cast<size_t>(
        std::ceil((length - first_range) / sample_step)) + 1;
    visited_grids.reserve(samples * static_cast<size_t>(
        (2 * grid_radius + 1) * (2 * grid_radius + 1)));

    // Visit only voxel cells surrounding the ray instead of scanning the map.
    for (double range = first_range; range <= length + sample_step;
         range += sample_step)
    {
        const Eigen::Vector3d center = origin +
            std::min(range, length) * direction;
        const IVoxType::KeyType center_key = map.Pos2Grid(center.cast<float>());
        for (int dx = -grid_radius; dx <= grid_radius; ++dx)
            for (int dy = -grid_radius; dy <= grid_radius; ++dy)
                for (int dz = -grid_radius; dz <= grid_radius; ++dz)
                {
                    const IVoxType::KeyType key = center_key +
                        IVoxType::KeyType(dx, dy, dz);
                    if (!visited_grids.insert(key).second) continue;
                    const auto grid = map.grids_map_.find(key);
                    if (grid == map.grids_map_.end()) continue;
                    const auto &node = grid->second->second;
                    for (size_t point_index = 0; point_index < node.Size(); ++point_index)
                    {
                        const PointType point = node.GetPoint(point_index);
                        const Eigen::Vector3d relative =
                            point.getVector3fMap().cast<double>() - origin;
                        const double axial_range = relative.dot(direction);
                        if (axial_range < first_range || axial_range > length) continue;
                        const Eigen::Vector3d radial =
                            relative - axial_range * direction;
                        if (radial.squaredNorm() > radius * radius) continue;
                        const size_t bin = std::min(
                            static_cast<size_t>((axial_range - first_range) /
                                                bin_length),
                            bin_count - 1);
                        ++counts[bin];
                        if (!collect_blocking_points &&
                            counts[bin] >= required_counts[bin])
                        {
                            result.blocked = true;
                            result.peak_density = counts[bin] /
                                (M_PI * radius * radius *
                                 std::min(bin_length,
                                     length - first_range - bin * bin_length));
                            return result;
                        }
                        if (collect_blocking_points)
                        {
                            geometry_msgs::Point ros_point;
                            ros_point.x = point.x;
                            ros_point.y = point.y;
                            ros_point.z = point.z;
                            points_by_bin[bin].push_back(ros_point);
                        }
                    }
                }
    }

    for (size_t i = 0; i < counts.size(); ++i)
    {
        const double remaining = length - first_range - i * bin_length;
        const double volume = M_PI * radius * radius *
            std::min(bin_length, remaining);
        if (volume <= 0.0) continue;
        const double density = counts[i] / volume;
        result.peak_density = std::max(result.peak_density, density);
        if (density >= density_threshold &&
            counts[i] >= required_counts[i])
        {
            result.blocked = true;
            if (collect_blocking_points)
                result.blocking_points.insert(result.blocking_points.end(),
                                              points_by_bin[i].begin(),
                                              points_by_bin[i].end());
        }
    }
    return result;
}

std_msgs::ColorRGBA satelliteStageColor(SatelliteMarkerStage stage,
                                        float alpha = 1.0f)
{
    std_msgs::ColorRGBA color;
    color.a = alpha;
    switch (stage)
    {
        case SatelliteMarkerStage::Raw:
            color.r = color.g = color.b = 0.55f;
            break;
        case SatelliteMarkerStage::Valid:
            color.r = 1.0f; color.g = 0.72f; color.b = 0.05f;
            break;
        case SatelliteMarkerStage::RtkCandidate:
            color.r = 0.1f; color.g = 0.95f; color.b = 0.25f;
            break;
    }
    return color;
}

const char *satelliteStageName(SatelliteMarkerStage stage)
{
    switch (stage)
    {
        case SatelliteMarkerStage::Raw: return "RAW";
        case SatelliteMarkerStage::Valid: return "VALID";
        case SatelliteMarkerStage::RtkCandidate: return "RTK";
    }
    return "UNKNOWN";
}

geometry_msgs::Point eigenToRosPoint(const Eigen::Vector3d &point)
{
    geometry_msgs::Point output;
    output.x = point.x();
    output.y = point.y();
    output.z = point.z();
    return output;
}

void writeStateEstimate(double timestamp, const state_output &state,
                        const GNSSProcess *gnss, bool gnss_updated)
{
    if (!fout_state) return;

    const bool ecef_valid = gnss != nullptr && gnss->gnss_ready;
    Eigen::Matrix3d ecef_from_local = Eigen::Matrix3d::Identity();
    Eigen::Vector3d ecef_anchor = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    if (ecef_valid)
    {
        ecef_from_local = gnss->R_ecef_enu;
        ecef_anchor = gnss->anc_ecef;
        if (gnss->p_assign->isamCurrentEstimate.exists(E(0)) &&
            gnss->p_assign->isamCurrentEstimate.exists(P(0)))
        {
            ecef_anchor = gnss->p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0));
            ecef_from_local =
                gnss->p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix();
        }
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d ecef_position = Eigen::Vector3d::Constant(nan);
    Eigen::Vector3d ecef_velocity = Eigen::Vector3d::Constant(nan);
    Eigen::Vector3d ecef_gravity = Eigen::Vector3d::Constant(nan);
    if (ecef_valid)
    {
        ecef_position = ecef_anchor + ecef_from_local * state.pos;
        ecef_velocity = ecef_from_local * state.vel;
        ecef_gravity = ecef_from_local * state.gravity;
    }
    const Eigen::Quaterniond local_q(state.rot);
    const Eigen::Quaterniond ecef_q = ecef_valid
        ? Eigen::Quaterniond(ecef_from_local * state.rot)
        : Eigen::Quaterniond(nan, nan, nan, nan);
    const Eigen::Quaterniond alignment_q = ecef_valid
        ? Eigen::Quaterniond(ecef_from_local)
        : Eigen::Quaterniond(nan, nan, nan, nan);
    const Eigen::Quaterniond lidar_imu_q(state.offset_R_L_I);
    const double gt_query_timestamp = timestamp + time_diff_gnss_local;
    bool gt_valid = false;
    Eigen::Vector3d gt_ecef_position = Eigen::Vector3d::Constant(nan);
    if (!gt_ecef_samples.empty() && std::isfinite(gt_query_timestamp))
    {
        const auto upper = std::lower_bound(
            gt_ecef_samples.begin(), gt_ecef_samples.end(), gt_query_timestamp,
            [](const Eigen::Vector4d &sample, double query_time)
            {
                return sample[0] < query_time;
            });
        if (upper != gt_ecef_samples.end() &&
            (*upper)[0] == gt_query_timestamp)
        {
            gt_ecef_position = upper->segment<3>(1);
            gt_valid = gt_ecef_position.allFinite();
        }
        else if (upper != gt_ecef_samples.begin() &&
                 upper != gt_ecef_samples.end())
        {
            const auto lower = std::prev(upper);
            const double dt = (*upper)[0] - (*lower)[0];
            if (std::isfinite(dt) && dt > 0.0)
            {
                const double alpha =
                    (gt_query_timestamp - (*lower)[0]) / dt;
                gt_ecef_position =
                    (1.0 - alpha) * lower->segment<3>(1) +
                    alpha * upper->segment<3>(1);
                gt_valid = gt_ecef_position.allFinite();
            }
        }
    }
    // Keep the pure backend state separate from the high-rate frontend state.
    // The backend sample is intentionally repeated between GNSS updates, but
    // its own timestamp lets readers retain exactly one row per graph epoch.
    bool backend_state_valid = false;
    double backend_timestamp = nan;
    Eigen::Vector3d backend_local_position = Eigen::Vector3d::Constant(nan);
    Eigen::Vector3d backend_ecef_position = Eigen::Vector3d::Constant(nan);
    Eigen::Vector3d backend_local_velocity = Eigen::Vector3d::Constant(nan);
    Eigen::Vector3d backend_ecef_velocity = Eigen::Vector3d::Constant(nan);
    Eigen::Quaterniond backend_local_q(nan, nan, nan, nan);
    Eigen::Quaterniond backend_ecef_q(nan, nan, nan, nan);
    if (ecef_valid && !nolidar && gnss->frame_num > 0)
    {
        try
        {
            const gtsam::Key backend_navigation_key = A(gnss->frame_num - 1);
            const gtsam::Key backend_attitude_key = R(gnss->frame_num - 1);
            if (gnss->p_assign->isamCurrentEstimate.exists(backend_navigation_key) &&
                gnss->p_assign->isamCurrentEstimate.exists(backend_attitude_key))
            {
                const gtsam::Vector6 backend_navigation =
                    gnss->p_assign->isamCurrentEstimate.at<gtsam::Vector6>(
                        backend_navigation_key);
                const Eigen::Matrix3d backend_local_rotation =
                    gnss->p_assign->isamCurrentEstimate.at<gtsam::Rot3>(
                        backend_attitude_key).matrix();
                backend_local_position = backend_navigation.segment<3>(0);
                backend_local_velocity = backend_navigation.segment<3>(3);
                backend_ecef_position =
                    ecef_anchor + ecef_from_local * backend_local_position;
                backend_ecef_velocity =
                    ecef_from_local * backend_local_velocity;
                backend_local_q = Eigen::Quaterniond(backend_local_rotation);
                backend_ecef_q = Eigen::Quaterniond(
                    ecef_from_local * backend_local_rotation);
                backend_timestamp = gnss->last_gnss_time;
                backend_state_valid = std::isfinite(backend_timestamp) &&
                    backend_ecef_position.allFinite();
            }
        }
        catch (const std::exception &exception)
        {
            ROS_WARN_STREAM_THROTTLE(
                2.0, "[STATE-LOG] backend state unavailable: "
                         << exception.what());
        }
    }
    const size_t input_satellites = gnss ? gnss->latestInputSatelliteCount() : 0;
    const size_t valid_satellites = gnss ? gnss->latestValidSatelliteCount() : 0;
    const size_t rtk_satellites = gnss ? gnss->rtkSatelliteDirections().size() : 0;
    const auto covariance_eigenvalues = [&](int offset) -> Eigen::Vector3d
    {
        const Eigen::Matrix3d covariance =
            0.5 * (kf_output.P_.block<3, 3>(offset, offset) +
                   kf_output.P_.block<3, 3>(offset, offset).transpose());
        if (!covariance.allFinite())
            return Eigen::Vector3d::Constant(nan);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
            covariance, Eigen::EigenvaluesOnly);
        if (solver.info() != Eigen::Success)
            return Eigen::Vector3d::Constant(nan);
        return solver.eigenvalues();
    };
    // state_output tangent ordering: position [0:3], rotation [3:6],
    // velocity [6:9]. Eigenvalues are logged in ascending order.
    const Eigen::Vector3d frontend_position_covariance_eigenvalues =
        covariance_eigenvalues(0);
    const Eigen::Vector3d frontend_rotation_covariance_eigenvalues =
        covariance_eigenvalues(3);
    const Eigen::Vector3d frontend_velocity_covariance_eigenvalues =
        covariance_eigenvalues(6);
    const auto write_vector = [&](const Eigen::Vector3d &value)
    {
        fout_state << ',' << value.x() << ',' << value.y() << ',' << value.z();
    };
    fout_state << timestamp << ',' << (gnss ? gnss->last_gnss_time : nan)
               << ',' << static_cast<int>(ecef_valid);
    write_vector(state.pos);
    write_vector(ecef_position);
    write_vector(state.vel);
    write_vector(ecef_velocity);
    fout_state << ',' << local_q.w() << ',' << local_q.x()
               << ',' << local_q.y() << ',' << local_q.z()
               << ',' << ecef_q.w() << ',' << ecef_q.x()
               << ',' << ecef_q.y() << ',' << ecef_q.z();
    write_vector(state.omg);
    write_vector(state.acc);
    write_vector(state.bg);
    write_vector(state.ba);
    write_vector(state.gravity);
    write_vector(ecef_gravity);
    write_vector(ecef_anchor);
    fout_state << ',' << alignment_q.w() << ',' << alignment_q.x()
               << ',' << alignment_q.y() << ',' << alignment_q.z();
    fout_state << ',' << backend_timestamp
               << ',' << static_cast<int>(backend_state_valid);
    write_vector(backend_local_position);
    write_vector(backend_ecef_position);
    write_vector(backend_local_velocity);
    write_vector(backend_ecef_velocity);
    fout_state << ',' << backend_local_q.w() << ',' << backend_local_q.x()
               << ',' << backend_local_q.y() << ',' << backend_local_q.z()
               << ',' << backend_ecef_q.w() << ',' << backend_ecef_q.x()
               << ',' << backend_ecef_q.y() << ',' << backend_ecef_q.z();
    fout_state << ',' << gt_query_timestamp
               << ',' << static_cast<int>(gt_valid);
    write_vector(gt_ecef_position);
    write_vector(state.offset_T_L_I);
    fout_state << ',' << lidar_imu_q.w() << ',' << lidar_imu_q.x()
               << ',' << lidar_imu_q.y() << ',' << lidar_imu_q.z();
    fout_state << ',' << input_satellites << ',' << valid_satellites
               << ',' << rtk_satellites
               << ',' << static_cast<int>(ecef_valid)
               << ',' << static_cast<int>(gnss_updated)
               << ',' << (gnss ? gnss->rtk_solution_type : "STANDARD")
               << ',' << (gnss ? gnss->ambiguity_fix_status : "DISABLED")
               << ',' << (gnss ? gnss->last_lambda_ratio : 0.0)
               << ',' << (gnss ? gnss->last_lambda_gaussian_success_lower_bound : 0.0)
               << ',' << (gnss ? gnss->last_lambda_cn_success_lower_bound : 0.0)
               << ',' << (gnss ? gnss->rtk_float_ambiguity_count : 0)
               << ',' << (gnss ? gnss->rtk_fixed_ambiguity_count : 0)
               << ',' << (gnss ? gnss->rtk_double_difference_factors : 0)
               << ',' << (gnss ? gnss->rtk_carrier_candidates_epoch : 0)
               << ',' << (gnss ? gnss->rtk_carrier_accepted_epoch : 0)
               << ',' << (gnss ? gnss->rtk_carrier_prefit_rejected_epoch : 0)
               << ',' << (gnss ? gnss->rtk_carrier_health_rejected_epoch : 0)
               << ',' << (gnss ? gnss->rtk_carrier_delayed_epoch : 0)
               << ',' << (gnss ? gnss->rtk_mean_satellite_health_epoch : 1.0)
               << ',' << frontend_position_covariance_eigenvalues.x()
               << ',' << frontend_position_covariance_eigenvalues.y()
               << ',' << frontend_position_covariance_eigenvalues.z()
               << ',' << frontend_rotation_covariance_eigenvalues.x()
               << ',' << frontend_rotation_covariance_eigenvalues.y()
               << ',' << frontend_rotation_covariance_eigenvalues.z()
               << ',' << frontend_velocity_covariance_eigenvalues.x()
               << ',' << frontend_velocity_covariance_eigenvalues.y()
               << ',' << frontend_velocity_covariance_eigenvalues.z()
               << ",6\n";
}

/**
 * Draw a compact satellite sky view around the rover antenna.  Each satellite
 * is assigned its highest processing stage so overlapping layers remain clear:
 * grey = raw-only, amber = front-end valid, green = synchronized RTK candidate.
 *
 * Satellite ECEF positions are tens of thousands of kilometres away and
 * cannot share a useful RViz scale with a LiDAR map.  Each marker therefore
 * lies at display_radius metres from the antenna along the true local LOS.
 * The label and ray make clear that this is an equivalent display position.
 */
void publishRtkSatellites(const ros::Publisher &publisher,
                          const GNSSProcess &gnss,
                          const IVoxType *map,
                          const Eigen::Vector3d &receiver_local,
                          double timestamp)
{
    static bool previously_published = false;
    std::map<uint32_t, VisualizedSatellite> satellites;
    for (const auto &direction : gnss.rawSatelliteDirections())
        satellites[direction.satellite] = {direction, SatelliteMarkerStage::Raw};
    for (const auto &direction : gnss.validSatelliteDirections())
        satellites[direction.satellite] = {direction, SatelliteMarkerStage::Valid};

    // RTK candidates are retained from the latest synchronized base epoch.
    // Upgrade only satellites that are still valid in the current rover epoch,
    // avoiding stale green markers after a satellite disappears.
    for (const auto &direction : gnss.rtkSatelliteDirections())
    {
        const auto found = satellites.find(direction.satellite);
        if (found == satellites.end() ||
            found->second.stage != SatelliteMarkerStage::Valid) continue;
        found->second.stage = SatelliteMarkerStage::RtkCandidate;
    }
    if (satellites.empty() && !previously_published) return;

    visualization_msgs::Marker clear;
    clear.header.frame_id = "camera_init";
    clear.header.stamp = ros::Time().fromSec(timestamp);
    clear.action = visualization_msgs::Marker::DELETEALL;
    publisher.publish(clear);
    previously_published = !satellites.empty();
    if (satellites.empty()) return;

    const auto make_points = [&](const std::string &name,
                                 SatelliteMarkerStage stage)
    {
        visualization_msgs::Marker marker;
        marker.header = clear.header;
        marker.ns = name;
        marker.id = 0;
        marker.type = visualization_msgs::Marker::SPHERE_LIST;
        marker.action = visualization_msgs::Marker::ADD;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = marker.scale.y = marker.scale.z = 1.8;
        marker.color = satelliteStageColor(stage);
        return marker;
    };
    const auto make_rays = [&](const std::string &name,
                               SatelliteMarkerStage stage)
    {
        visualization_msgs::Marker marker;
        marker.header = clear.header;
        marker.ns = name;
        marker.id = 0;
        marker.type = visualization_msgs::Marker::LINE_LIST;
        marker.action = visualization_msgs::Marker::ADD;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.14;
        marker.color = satelliteStageColor(stage, 0.45f);
        return marker;
    };

    visualization_msgs::Marker raw_points =
        make_points("satellites_raw_only", SatelliteMarkerStage::Raw);
    visualization_msgs::Marker valid_points =
        make_points("satellites_valid", SatelliteMarkerStage::Valid);
    visualization_msgs::Marker rtk_points =
        make_points("satellites_rtk_candidates",
                    SatelliteMarkerStage::RtkCandidate);
    visualization_msgs::Marker raw_rays =
        make_rays("satellite_rays_raw_only", SatelliteMarkerStage::Raw);
    visualization_msgs::Marker valid_rays =
        make_rays("satellite_rays_valid", SatelliteMarkerStage::Valid);
    visualization_msgs::Marker rtk_rays =
        make_rays("satellite_rays_rtk_candidates",
                  SatelliteMarkerStage::RtkCandidate);
    visualization_msgs::Marker blocked_points =
        make_points("satellites_blocked", SatelliteMarkerStage::Raw);
    visualization_msgs::Marker blocked_rays =
        make_rays("satellite_rays_blocked", SatelliteMarkerStage::Raw);
    blocked_points.color.r = blocked_rays.color.r = 1.0f;
    blocked_points.color.g = blocked_rays.color.g = 0.05f;
    blocked_points.color.b = blocked_rays.color.b = 0.05f;
    blocked_points.color.a = 1.0f;
    blocked_rays.color.a = 0.9f;
    blocked_rays.scale.x = 0.24;
    visualization_msgs::Marker blocking_cloud;
    blocking_cloud.header = clear.header;
    blocking_cloud.ns = "satellite_obstruction_points";
    blocking_cloud.id = 0;
    blocking_cloud.type = visualization_msgs::Marker::POINTS;
    blocking_cloud.action = visualization_msgs::Marker::ADD;
    blocking_cloud.pose.orientation.w = 1.0;
    blocking_cloud.scale.x = blocking_cloud.scale.y = 0.32;
    // Magenta is deliberately separate from every satellite-stage color and
    // from the red blocked ray, making the supporting map returns visible.
    blocking_cloud.color.r = 1.0f;
    blocking_cloud.color.g = 0.05f;
    blocking_cloud.color.b = 0.85f;
    blocking_cloud.color.a = 1.0f;

    const geometry_msgs::Point receiver_point = eigenToRosPoint(receiver_local);
    size_t label_id = 100;
    size_t raw_count = 0, valid_count = 0, rtk_count = 0, blocked_count = 0;
    for (const auto &entry : satellites)
    {
        const auto &direction = entry.second.direction;
        const SatelliteMarkerStage stage = entry.second.stage;
        const Eigen::Vector3d equivalent = rtkEquivalentSatellitePoint(
            receiver_local, direction.local_unit_direction,
            gnss.rtk_satellite_display_radius);
        const geometry_msgs::Point equivalent_point = eigenToRosPoint(equivalent);
        visualization_msgs::Marker *points = nullptr;
        visualization_msgs::Marker *rays = nullptr;
        SatelliteObstruction obstruction;
        const bool blocked = stage != SatelliteMarkerStage::Raw &&
            gnss.nlosBlockedSatellites().count(direction.satellite) > 0;
        // Classification was already performed before DD selection. Re-run
        // only blocked rays when the supporting magenta points are requested.
        if (blocked && map != nullptr)
            obstruction = detectSatelliteObstruction(
                *map, receiver_local, direction.local_unit_direction,
                gnss.rtk_satellite_obstruction_range,
                gnss.rtk_satellite_obstruction_radius,
                gnss.rtk_satellite_obstruction_bin_length,
                gnss.rtk_satellite_obstruction_min_range,
                gnss.rtk_satellite_obstruction_density);
        if (blocked)
        {
            points = &blocked_points; rays = &blocked_rays; ++blocked_count;
            blocking_cloud.points.insert(blocking_cloud.points.end(),
                                         obstruction.blocking_points.begin(),
                                         obstruction.blocking_points.end());
        }
        else if (stage == SatelliteMarkerStage::Raw)
        {
            points = &raw_points; rays = &raw_rays; ++raw_count;
        }
        else if (stage == SatelliteMarkerStage::Valid)
        {
            points = &valid_points; rays = &valid_rays; ++valid_count;
        }
        else
        {
            points = &rtk_points; rays = &rtk_rays; ++rtk_count;
        }
        points->points.push_back(equivalent_point);
        rays->points.push_back(receiver_point);
        rays->points.push_back(equivalent_point);

        visualization_msgs::Marker label;
        label.header = clear.header;
        label.ns = "satellite_stage_labels";
        label.id = static_cast<int>(label_id++);
        label.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        label.action = visualization_msgs::Marker::ADD;
        label.pose.position = equivalent_point;
        label.pose.position.z += 1.8;
        label.pose.orientation.w = 1.0;
        label.scale.z = 1.8;
        label.color = blocked ? blocked_points.color : satelliteStageColor(stage);
        std::ostringstream label_text;
        label_text << gnss_comm::sat2str(direction.satellite)
                   << " [" << satelliteStageName(stage);
        if (blocked) label_text << ", BLOCKED";
        const double slip_free_seconds =
            gnss.satelliteSlipFreeTrackingSeconds(direction.satellite);
        if (slip_free_seconds >= 0.0)
          label_text << ", LOCK " << std::fixed << std::setprecision(1)
                     << slip_free_seconds << " s";
        else
          label_text << ", LOCK --";
        label_text << ']';
        label.text = label_text.str();
        publisher.publish(label);
    }

    if (!raw_points.points.empty())
    {
        publisher.publish(raw_points);
        publisher.publish(raw_rays);
    }
    if (!valid_points.points.empty())
    {
        publisher.publish(valid_points);
        publisher.publish(valid_rays);
    }
    if (!rtk_points.points.empty())
    {
        publisher.publish(rtk_points);
        publisher.publish(rtk_rays);
    }
    if (!blocked_points.points.empty())
    {
        publisher.publish(blocked_points);
        publisher.publish(blocked_rays);
    }
    if (!blocking_cloud.points.empty()) publisher.publish(blocking_cloud);

    visualization_msgs::Marker legend;
    legend.header = clear.header;
    legend.ns = "satellite_stage_legend";
    legend.id = 0;
    legend.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
    legend.action = visualization_msgs::Marker::ADD;
    legend.pose.position = receiver_point;
    legend.pose.position.z += 4.0;
    legend.pose.orientation.w = 1.0;
    legend.scale.z = 1.5;
    legend.color.r = legend.color.g = legend.color.b = 1.0f;
    legend.color.a = 0.95f;
    legend.text = "RAW-only(gray): " + std::to_string(raw_count) +
                  "  VALID(amber): " + std::to_string(valid_count) +
                  "  RTK(green): " + std::to_string(rtk_count) +
                  "  BLOCKED(red): " + std::to_string(blocked_count) +
                  "  obstruction points(magenta)";
    publisher.publish(legend);
}

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

Eigen::Matrix<double, 24, 24> navigationSqrtInformation()
{
    // The GNSS factor graph consumes the original navigation-state ordering.
    // Marginalize the appended LiDAR extrinsics by taking the navigation
    // covariance block before converting it to square-root information.
    const double covariance_scale =
        p_gnss ? p_gnss->frontend_covariance_scale : 1.0;
    const Eigen::Matrix<double, 24, 24> navigation_covariance =
        covariance_scale * kf_output.P_.block<24, 24>(0, 0);
    return Eigen::LLT<Eigen::Matrix<double, 24, 24>>(
        navigation_covariance.inverse()).matrixL().transpose();
}

void pointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu;
    {
        p_body_imu = kf_output.x_.offset_R_L_I * p_body_lidar +
                     kf_output.x_.offset_T_L_I;
    }
    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void MapIncremental() {
    PointVector points_to_add;
    int cur_pts = feats_down_world->size();
    points_to_add.reserve(cur_pts);
    
    for (size_t i = 0; i < cur_pts; ++i) {
        /* decide if need add to map */
        PointType &point_world = feats_down_world->points[i];
        if (!Nearest_Points[i].empty()) {
            const PointVector &points_near = Nearest_Points[i];

            Eigen::Vector3f center =
                ((point_world.getVector3fMap() / filter_size_map_min).array().floor() + 0.5) * filter_size_map_min;
            bool need_add = true;
            for (int readd_i = 0; readd_i < points_near.size(); readd_i++) {
                Eigen::Vector3f dis_2_center = points_near[readd_i].getVector3fMap() - center;
                if (fabs(dis_2_center.x()) < 0.5 * filter_size_map_min &&
                    fabs(dis_2_center.y()) < 0.5 * filter_size_map_min &&
                    fabs(dis_2_center.z()) < 0.5 * filter_size_map_min) {
                    need_add = false;
                    break;
                }
            }
            if (need_add) {
                points_to_add.emplace_back(point_world);
            }
        } else {
            points_to_add.emplace_back(point_world);
        }
    }
    ivox_->AddPoints(points_to_add);
}

void publish_init_map(const ros::Publisher & pubLaserCloudFullRes)
{
    int size_init_map = init_feats_world->size();

    sensor_msgs::PointCloud2 laserCloudmsg;
                
    pcl::toROSMsg(*init_feats_world, laserCloudmsg);
        
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "camera_init";
    pubLaserCloudFullRes.publish(laserCloudmsg);
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFullRes)
{
    if (scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(feats_down_body); // (points_num); // 
        int size = laserCloudFullRes->points.size();

        PointCloudXYZI::Ptr   laserCloudWorld(new PointCloudXYZI(size, 1));
        
        for (int i = 0; i < size; i++)
        {
            // if (i % 3 == 0)
            {
            laserCloudWorld->points[i].x = feats_down_world->points[i].x; // updatedmap[i / 3](0); // 
            laserCloudWorld->points[i].y = feats_down_world->points[i].y; // updatedmap[i / 3](1); // 
            laserCloudWorld->points[i].z = feats_down_world->points[i].z; // updatedmap[i / 3](2); // 
            laserCloudWorld->points[i].intensity = feats_down_world->points[i].intensity; // feats_down_world->points[i].y; // updatedmap[i / 3](2); //feats_down_world->points[i].z; // 
            }
        }
        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time); // (map_time); // 
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFullRes.publish(laserCloudmsg);
        // publish_count -= PUBFRAME_PERIOD;
    }
    
    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = points_num; // feats_down_world->points.size();
        PointCloudXYZI::Ptr   laserCloudWorld(new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            laserCloudWorld->points[i].x = feats_down_world->points[i].x; // updatedmap[i](0); //
            laserCloudWorld->points[i].y = feats_down_world->points[i].y; // updatedmap[i](1); //
            laserCloudWorld->points[i].z = feats_down_world->points[i].z; // updatedmap[i](2); //
            laserCloudWorld->points[i].intensity = feats_down_world->points[i].intensity; // updatedmap[i](2); //
        }

        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        pointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
}

template<typename T>
void set_posestamp(T & out)
{
    {
        out.position.x = kf_output.x_.pos(0);
        out.position.y = kf_output.x_.pos(1);
        out.position.z = kf_output.x_.pos(2);
        Eigen::Quaterniond q(kf_output.x_.rot);
        out.orientation.x = q.coeffs()[0];
        out.orientation.y = q.coeffs()[1];
        out.orientation.z = q.coeffs()[2];
        out.orientation.w = q.coeffs()[3];
    }
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "aft_mapped";
    if (publish_odometry_without_downsample)
    {
        odomAftMapped.header.stamp = ros::Time().fromSec(time_current);
    }
    else
    {
        odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);
    }
    set_posestamp(odomAftMapped.pose.pose);
    
    pubOdomAftMapped.publish(odomAftMapped);

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "aft_mapped" ) );
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose.pose);
    // msg_body_pose.header.stamp = ros::Time::now();
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";
    static int jjj = 0;
    jjj++;
    // if (jjj % 2 == 0) // if path is too large, the rvis will crash
    {
        path.poses.emplace_back(msg_body_pose);
        pubPath.publish(path);
    }
}        

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh("~");
    // Use exactly one callback-processing mechanism. One callback thread keeps
    // callbacks ordered while the mapping loop consumes protected queues.
    ros::AsyncSpinner spinner(1);
    spinner.start();
    readParameters(nh);
    cout<<"lidar_type: "<<lidar_type<<endl;
    ivox_ = std::make_shared<IVoxType>(ivox_options_);
    ivox_last_ = std::make_shared<IVoxType>(ivox_options_); //(*ivox_);
    
    path.header.stamp    = ros::Time().fromSec(lidar_end_time);
    path.header.frame_id ="camera_init";

    /*** variables definition for counting ***/
    int frame_num = 0;
    double aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_propag = 0;

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    {
        Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
        kf_output.x_.offset_T_L_I = Lidar_T_wrt_IMU;
        kf_output.x_.offset_R_L_I = Lidar_R_wrt_IMU;
        ROS_INFO_STREAM("LiDAR-IMU online extrinsic calibration: "
                        << (online_calibrate_lidar_extrinsics ? "enabled" : "disabled")
                        << ", initial T=[" << Lidar_T_wrt_IMU.transpose() << "]");
    }

    p_imu->lidar_type = p_pre->lidar_type = lidar_type;
    p_imu->imu_en = imu_en;
    if (GNSS_ENABLE)
    {
        std::copy(default_gnss_iono_params.begin(), default_gnss_iono_params.end(), 
            std::back_inserter(p_gnss->p_assign->latest_gnss_iono_params));
        p_gnss->Tex_imu_r << VEC_FROM_ARRAY(extrinT_gnss);
        p_gnss->gnss_ready = false; // gnss_quick_init; // edit
        p_gnss->nolidar = nolidar; // edit
        p_gnss->pre_integration->setnoise();
        // Reuse the cylindrical LiDAR-map LOS test before current-epoch DD
        // reference/subject selection and carrier-factor insertion.
        p_gnss->setSatelliteNlosTest(
            [](const Eigen::Vector3d &receiver_local,
               const Eigen::Vector3d &local_unit_direction)
            {
                if (!ivox_) return false;
                return detectSatelliteObstruction(
                    *ivox_, receiver_local, local_unit_direction,
                    p_gnss->rtk_satellite_obstruction_range,
                    p_gnss->rtk_satellite_obstruction_radius,
                    p_gnss->rtk_satellite_obstruction_bin_length,
                    p_gnss->rtk_satellite_obstruction_min_range,
                    p_gnss->rtk_satellite_obstruction_density,
                    false).blocked;
            });

        if (p_gnss->p_assign->ephem_from_rinex)
        {
            p_gnss->p_assign->Ephemfromrinex(LOCAL_FILE_DIR(ephem_fname));
        }
    }
    kf_output.init_dyn_share_modified_3h(get_f_output, df_dx_output, h_model_output, h_model_IMU_output, h_model_GNSS_output);
    Eigen::Matrix<double, STATE_OUTPUT_DOF, STATE_OUTPUT_DOF> P_init_output;
    reset_cov_output(P_init_output);
    kf_output.change_P(P_init_output);
    Eigen::Matrix<double, STATE_OUTPUT_DOF, STATE_OUTPUT_DOF> Q_output = process_noise_cov_output();
    open_file();

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? \
        nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : \
        nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);

    ros::Subscriber sub_ephem, sub_glo_ephem, sub_gnss_meas, sub_gnss_iono_params;
    ros::Subscriber sub_gnss_time_pluse_info, sub_local_trigger_info;
    ros::Subscriber sub_rtk_pvt_info, sub_rtk_ecef_info, sub_rtk_lla_info;
    if (GNSS_ENABLE)
    {
        sub_ephem = nh.subscribe(gnss_ephem_topic, 10000, gnss_ephem_callback);
        sub_glo_ephem = nh.subscribe(gnss_glo_ephem_topic, 10000, gnss_glo_ephem_callback);
        if (p_gnss->p_assign->obs_from_rinex)
        {
            sub_gnss_meas = nh.subscribe("/gnss_preprocessor_node/GNSSPsrCarRov1", 200, gnss_meas_callback_urbannav);
            sub_rtk_ecef_info = nh.subscribe(
                "/gnss_preprocessor_node/ECEFSolutionRTK", 500,
                rtklibOdomHandler);
        }
        else
        {
            sub_gnss_meas = nh.subscribe(gnss_meas_topic, 10000, gnss_meas_callback);
            
            sub_rtk_lla_info = nh.subscribe(rtk_lla_topic, 1000, rtk_lla_callback);
        }

        // Always record the receiver PVT stream. pvt_is_gt only controls
        // whether it also supplies global-alignment observations.
        sub_rtk_pvt_info = nh.subscribe(rtk_pvt_topic, 1000, rtk_pvt_callback);
        const bool gt_file_configured = std::any_of(
            gt_fname.begin(), gt_fname.end(),
            [](unsigned char character) { return !std::isspace(character); });
        if (gt_file_configured)
        {
            std::vector<Eigen::Vector4d> gt_holder;
            if (gt_file_type == LIVOX)
            {
                GtfromTXT_LIVOX(LOCAL_FILE_DIR(gt_fname), gt_holder);
            }
            else if (gt_file_type == URBAN)
            {
                GtfromTXT_URBAN(LOCAL_FILE_DIR(gt_fname), gt_holder);
            }
            else if (gt_file_type == M2DGR)
            {
                GtfromTXT_M2DGR(LOCAL_FILE_DIR(gt_fname), gt_holder);
            }
            else if (gt_file_type == INERTIAL_EXPLORER)
            {
                GtfromTXT_INERTIAL_EXPLORER(LOCAL_FILE_DIR(gt_fname), gt_holder);
            }
            std::cout << "check gt size:" << gt_holder.size() << std::endl;
            gt_ecef_samples.clear();
            gt_ecef_samples.reserve(gt_holder.size());
            for (const Eigen::Vector4d &sample : gt_holder)
            {
                Eigen::Vector4d ecef_sample;
                ecef_sample[0] = sample[0];
                ecef_sample.segment<3>(1) =
                    gt_file_type == M2DGR
                        ? sample.segment<3>(1)
                        : geo2ecef(sample.segment<3>(1));
                if (ecef_sample.allFinite())
                    gt_ecef_samples.push_back(ecef_sample);
            }
            std::sort(
                gt_ecef_samples.begin(), gt_ecef_samples.end(),
                [](const Eigen::Vector4d &left, const Eigen::Vector4d &right)
                {
                    return left[0] < right[0];
                });
            ROS_INFO_STREAM("[GT-LOG] loaded " << gt_ecef_samples.size()
                            << " ECEF samples from " << LOCAL_FILE_DIR(gt_fname));

            // Preserve the historical option in which file GT also fills the
            // evaluation PVT containers. It remains independent of CSV GT logging.
            if (!p_gnss->p_assign->pvt_is_gt)
            {
                for (size_t i = 0; i < gt_holder.size(); ++i)
                {
                    if (gt_file_type == M2DGR)
                        inputpvt_ecef(gt_holder[i][0], gt_holder[i][1],
                            gt_holder[i][2], gt_holder[i][3],
                            p_gnss->first_lla_pvt, p_gnss->first_xyz_ecef_pvt,
                            p_gnss->pvt_time, p_gnss->pvt_holder,
                            p_gnss->diff_holder, p_gnss->float_holder);
                    else
                        inputpvt_lla(gt_holder[i][0], gt_holder[i][1],
                            gt_holder[i][2], gt_holder[i][3],
                            p_gnss->first_lla_pvt, p_gnss->first_xyz_ecef_pvt,
                            p_gnss->pvt_time, p_gnss->pvt_holder,
                            p_gnss->diff_holder, p_gnss->float_holder);
                }
            }
        }
        sub_gnss_iono_params = nh.subscribe(gnss_iono_params_topic, 10000, gnss_iono_params_callback);

        if (gnss_local_online_sync)
        {
            sub_gnss_time_pluse_info = nh.subscribe(gnss_tp_info_topic, 100, 
                gnss_tp_info_callback);
            sub_local_trigger_info = nh.subscribe(local_trigger_info_topic, 100, 
                local_trigger_info_callback);
        }
        else
        {
            time_diff_gnss_local = gnss_local_time_diff; // 18.0
            p_gnss->inputGNSSTimeDiff(time_diff_gnss_local);
            time_diff_valid = true;
        }
    }
    else
    {
        sub_rtk_pvt_info = nh.subscribe(rtk_pvt_topic, 100, rtk_pvt_callback);
    }

    ros::Publisher pubLaserCloudFullRes = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 1000);
    ros::Publisher pubLaserCloudFullRes_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 1000);
    ros::Publisher pubLaserCloudEffect  = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 1000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 1000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/aft_mapped_to_init", 1000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path> 
            ("/path", 1000);
    ros::Publisher plane_pub = nh.advertise<visualization_msgs::Marker>
            ("/planner_normal", 1000);
    ros::Publisher rtk_satellite_pub = nh.advertise<visualization_msgs::Marker>
            ("/rtk_satellites", 100);
    // ros::Publisher pub_gnss_lla = nh.advertise<sensor_msgs::NavSatFix>("gnss_fused_lla", 1000);
    
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate loop_rate(500);
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        if(sync_packages(Measures, p_gnss->gnss_msg))
        {
            if (flg_reset)
            {
                ROS_WARN("reset when rosbag play back");
                p_imu->Reset();
                feats_undistort.reset(new PointCloudXYZI());
                {
                    state_out = state_output();
                    kf_output.x_.offset_T_L_I = Lidar_T_wrt_IMU;
                    kf_output.x_.offset_R_L_I = Lidar_R_wrt_IMU;
                    kf_output.change_P(P_init_output);
                }
                is_first_gnss = true;
                flg_first_scan = true;
                is_first_frame = true;
                flg_reset = false;
                init_map = false;
                
                {
                    ivox_.reset(new IVoxType(ivox_options_));
                    ivox_last_.reset(new IVoxType(ivox_options_)); // = std::make_shared<IVoxType>(*ivox_);
                    traj_manager.reset(new curvefitter::TrajectoryManager<4>());
                    // while (!empty_voxels.empty())
                    // {
                        // std::unordered_set<Eigen::Matrix<int, 3, 1>, faster_lio::hash_vec<3>>().swap(empty_voxels[0]);
                        // empty_voxels.pop_front();
                    // }
                }
            }

            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                flg_first_scan = false;
                if (first_imu_time < 1)
                {
                    first_imu_time = imu_next.header.stamp.toSec();
                    // printf("first imu time: %f acceleration: %f%f%f\n", first_imu_time, imu_next.linear_acceleration.x, imu_next.linear_acceleration.y, imu_next.linear_acceleration.z);
                }
                time_current = 0.0;
                if(imu_en)
                {
                    kf_output.x_.gravity << VEC_FROM_ARRAY(gravity);
                    // kf_output.x_.acc << VEC_FROM_ARRAY(gravity);
                    // kf_output.x_.acc *= -1; 

                    if (!nolidar && !imu_deque.empty())
                    {
                        while (Measures.lidar_beg_time > imu_next.header.stamp.toSec()) // if it is needed for the new map?
                        {
                            imu_deque.pop_front();
                            if (imu_deque.empty())
                            {
                                break;
                            }
                            imu_last = imu_next;
                            imu_next = *(imu_deque.front());
                            // imu_deque.pop();
                        }
                    }
                }
                else
                {
                    kf_output.x_.gravity << VEC_FROM_ARRAY(gravity); //_init);
                    kf_output.x_.acc << VEC_FROM_ARRAY(gravity); //_init);
                    kf_output.x_.acc *= -1; 
                    p_imu->imu_need_init_ = false;
                    // p_imu->after_imu_init_ = true;
                }  
                G_m_s2 = std::sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]);
                // if (GNSS_ENABLE)
                // {   
                //     // p_gnss->gnss_ready = true;
                //     // p_gnss->gtSAMgraphMade = true;
                //     set_gnss_offline_init(false);
                // }         
            }

            double t0, t5;
            t0 = omp_get_wtime();
            
            /*** downsample the feature points in a scan ***/
            p_imu->Process(Measures, feats_undistort);
            if(space_down_sample)
            {
                downSizeFilterSurf.setInputCloud(feats_undistort);
                downSizeFilterSurf.filter(*feats_down_body);
                sort(feats_down_body->points.begin(), feats_down_body->points.end(), time_list); 
            }
            else
            {
                feats_down_body = Measures.lidar;
                sort(feats_down_body->points.begin(), feats_down_body->points.end(), time_list); 
            }
            if (!nolidar)
            {
                time_seq = time_compressing<int>(feats_down_body);
                feats_down_size = feats_down_body->points.size();
            }
            else
            {
                time_seq.clear();
            }
         
            if (!p_imu->after_imu_init_)
            {
                if (!p_imu->imu_need_init_)
                { 
                    V3D tmp_gravity;
                    if (init_with_imu && imu_en)
                    {
                        tmp_gravity = - p_imu->mean_acc / p_imu->mean_acc.norm() * G_m_s2;
                    }
                    else
                    {   tmp_gravity << VEC_FROM_ARRAY(gravity_init);
                        p_imu->after_imu_init_ = true;
                    }
                    M3D rot_init;
                    p_imu->Set_init(tmp_gravity, rot_init);
                    // p_gnss->Rot_gnss_init = rot_init;  
                    kf_output.x_.rot = rot_init;
                    // kf_output.x_.rot; //.normalize();
                    kf_output.x_.acc = - rot_init.transpose() * kf_output.x_.gravity;
                }
                else{
                continue;}
            }
            /*** initialize the map ***/
            if(!init_map && !nolidar && !lose_lid)
            {
                feats_down_world->resize(feats_undistort->size());
                for(int i = 0; i < feats_undistort->size(); i++)
                {
                    {
                        pointBodyToWorld(&(feats_undistort->points[i]), &(feats_down_world->points[i]));
                    }
                }
                for (size_t i = 0; i < feats_down_world->size(); i++) 
                {
                    init_feats_world->points.emplace_back(feats_down_world->points[i]);
                }
                if(init_feats_world->size() < init_map_size) 
                {init_map = false;}
                else
                {   
                    ivox_->AddPoints(init_feats_world->points);
                    // 
                    publish_init_map(pubLaserCloudMap); //(pubLaserCloudFullRes);
                    
                    init_feats_world.reset(new PointCloudXYZI());
                    init_map = true;
                    if (GNSS_ENABLE) traj_manager->ResetTrajectory(pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                }
                continue;
            }

            /*** ICP and Kalman filter update ***/
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            Nearest_Points.resize(feats_down_size);
            // t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            crossmat_list.reserve(feats_down_size);
            pbody_list.reserve(feats_down_size);
            pimu_list.reserve(feats_down_size);
            // pbody_ext_list.reserve(feats_down_size);
                          
            for (size_t i = 0; i < feats_down_body->size(); i++)
            {
                V3D point_this(feats_down_body->points[i].x,
                            feats_down_body->points[i].y,
                            feats_down_body->points[i].z);
                pbody_list[i]=point_this;
                {
                    point_this = kf_output.x_.offset_R_L_I * point_this +
                                 kf_output.x_.offset_T_L_I;
                    pimu_list[i] = point_this;
                }
                M3D point_crossmat;
                point_crossmat << SKEW_SYM_MATRX(point_this);
                crossmat_list[i]=point_crossmat;
            }
            {     
                effct_feat_num = 0;
                /**** point by point update ****/
                if (time_seq.size() > 0)
                {
                    if (GNSS_ENABLE)  
                    {p_gnss->p_assign->process_feat_num += time_seq.size();
                    p_gnss->nolidar_cur = false;}
                double pcl_beg_time = Measures.lidar_beg_time;
                idx = -1;
                for (k = 0; k < time_seq.size(); k++)
                {
                    PointType &point_body  = feats_down_body->points[idx+time_seq[k]];

                    time_current = point_body.curvature / 1000.0 + pcl_beg_time;
                    if (time_current < time_predict_last_const)
                    {
                        continue;
                    }

                    if (is_first_frame)
                    {
                        if(imu_en && !imu_deque.empty())
                        {
                            while (time_current > imu_next.header.stamp.toSec())
                            {
                                imu_deque.pop_front();
                                if (imu_deque.empty()) break;
                                imu_last = imu_next;
                                imu_next = *(imu_deque.front());
                            }
                            angvel_avr<<imu_last.angular_velocity.x, imu_last.angular_velocity.y, imu_last.angular_velocity.z;
                            acc_avr   <<imu_last.linear_acceleration.x, imu_last.linear_acceleration.y, imu_last.linear_acceleration.z;
                            if (imu_deque.empty()) break;
                        }
                        if (GNSS_ENABLE)
                        {
                            // std::vector<Eigen::Vector3d>().swap(p_gnss->norm_vec_holder);
                            p_gnss->p_assign->process_feat_num = 0;
                            p_gnss->norm_vec_num = 0;
                            // acc_avr_norm = acc_avr * G_m_s2 / acc_norm;
                            // p_gnss->pre_integration->repropagate(kf_output.x_.ba, kf_output.x_.bg);
                            // p_gnss->pre_integration->setacc0gyr0(acc_avr_norm, angvel_avr);
                        }
                        is_first_frame = false;
                        time_update_last = time_current;
                        time_predict_last_const = time_current;
                    }
                    if(imu_en && !imu_deque.empty())
                    {
                        bool last_imu = imu_next.header.stamp.toSec() == imu_deque.front()->header.stamp.toSec();
                        while (imu_next.header.stamp.toSec() < time_predict_last_const && !imu_deque.empty())
                        {
                            if (!last_imu)
                            {
                                imu_last = imu_next;
                                imu_next = *(imu_deque.front());
                                break;
                            }
                            else
                            {
                                imu_deque.pop_front();
                                if (imu_deque.empty()) break;
                                imu_last = imu_next;
                                imu_next = *(imu_deque.front());
                            }
                            if (imu_deque.empty()) break;
                        }
                        bool imu_comes = time_current >= imu_next.header.stamp.toSec();
                        while (imu_comes) 
                        {
                            if (!p_gnss->gnss_msg.empty() && GNSS_ENABLE)
                            {   
                                gnss_cur = p_gnss->gnss_msg.front();
                                // printf("%f, %f, %f\n", time2sec(gnss_cur[0]->time), time_diff_gnss_local, time_predict_last_const);
                                while (time2sec(gnss_cur[0]->time) - time_diff_gnss_local < time_predict_last_const)
                                {
                                    p_gnss->gnss_msg.pop();
                                    if(!p_gnss->gnss_msg.empty())
                                    {
                                        gnss_cur = p_gnss->gnss_msg.front();
                                    }
                                    else
                                    {
                                        break;
                                    }
                                }
                                if (p_gnss->gnss_msg.empty()) break;
                                while ((imu_next.header.stamp.toSec() >= time2sec(gnss_cur[0]->time) - time_diff_gnss_local) && (time2sec(gnss_cur[0]->time) - time_diff_gnss_local >= time_predict_last_const))
                                {
                                    double dt = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_predict_last_const;
                                    double dt_cov = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_update_last;

                                    if (p_gnss->gnss_ready)
                                    {
                                        if (dt_cov > 0.0)
                                        {
                                            kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                        }
                                        kf_output.predict(dt, Q_output, input_in, true, false);
                                        // p_gnss->pre_integration->push_back(dt, kf_output.x_.acc + kf_output.x_.ba, kf_output.x_.omg + kf_output.x_.bg); // acc_avr, angvel_avr); 
                                        // p_gnss->processIMUOutput(dt, kf_output.x_.acc, kf_output.x_.omg);
                                        time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                        time_update_last = time_predict_last_const;
                                        p_gnss->processGNSS(gnss_cur, kf_output.x_);
                                        p_gnss->sqrt_lidar = navigationSqrtInformation();
                                        // p_gnss->sqrt_lidar *= 0.002;
                                        update_gnss = p_gnss->Evaluate(kf_output.x_);
                                        if (!p_gnss->gnss_ready)
                                        {
                                            flg_reset = true;
                                            p_gnss->gnss_msg.pop();
                                            if(!p_gnss->gnss_msg.empty())
                                            {
                                                gnss_cur = p_gnss->gnss_msg.front();
                                            }
                                            break; // ?
                                        }

                                        if (update_gnss &&
                                            p_gnss->enable_backend_to_frontend_feedback)
                                        {
                                            state_output out_state = kf_output.x_;
                                            kf_output.update_iterated_dyn_share_GNSS();
                                            Eigen::Vector3d pos_enu;
                                            if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                            // sensor_msgs::NavSatFix gnss_lla_msg;
                                            // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                            // gnss_lla_msg.header.frame_id = "camera_init";
                                            // gnss_lla_msg.latitude = pos_enu(0);
                                            // gnss_lla_msg.longitude = pos_enu(1);
                                            // gnss_lla_msg.altitude = pos_enu(2);
                                            // pub_gnss_lla.publish(gnss_lla_msg);
                                            if ((out_state.pos - kf_output.x_.pos).norm() > 0.1 && pose_graph_key_pose.size() > 4)
                                            {                                                
                                                curvefitter::PoseData pose_data;
                                                pose_data.timestamp = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                                map_time = pose_data.timestamp;
                                                pose_data.orientation = Sophus::SO3d(Eigen::Quaterniond(kf_output.x_.rot).normalized().toRotationMatrix());
                                                pose_data.position = kf_output.x_.pos;
                                                if (map_time > pose_graph_key_pose.back().timestamp) // + 1e-9)
                                                {
                                                    pose_time_vector.push_back(pose_data.timestamp);
                                                    pose_graph_key_pose.emplace_back(pose_data);
                                                }
                                                else
                                                // else if (map_time == pose_time_vector.back())
                                                {
                                                    pose_data.timestamp = pose_graph_key_pose.back().timestamp;
                                                    pose_graph_key_pose.back() = pose_data;
                                                }
                                                // curvefitter::Trajectory<4> traj(0.1);
                                                // std::shared_ptr<curvefitter::Trajectory<4> > Traj_ptr = std::make_shared<curvefitter::Trajectory<4> >(traj);  
                                                traj_manager->SetTrajectory(std::make_shared<curvefitter::Trajectory<4> >(0.025));
                                                traj_manager->FitCurve(pose_graph_key_pose[0].orientation.unit_quaternion(), pose_graph_key_pose[0].position, pose_time_vector[0], pose_time_vector.back(), pose_graph_key_pose);
                                                updatedmap.resize(points_num);
                                                updatedmap = traj_manager->GetUpdatedMapPoints(pose_time_vector, LiDAR_points);
                                                ivox_last_->AddPoints(updatedmap);
                                                ivox_->grids_map_ = ivox_last_->grids_map_;
                                                // for (auto &t : ivox_last_->grids_map_)
                                                // {
                                                    // ivox_->grids_map_[t.first] = (t.second);
                                                // }
                                                // ivox_ = std::make_shared<IVoxType>(*ivox_last_);
                                            }
                                            else
                                            {
                                                ivox_last_->grids_map_ = ivox_->grids_map_;
                                            }
                                            // reset_cov_output(kf_output.P_);
                                            traj_manager->ResetTrajectory(pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                                        }
                                    }
                                    else
                                    {
                                        if (dt_cov > 0.0)
                                        {
                                            kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                        }
                                        
                                        kf_output.predict(dt, Q_output, input_in, true, false);

                                        time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                        time_update_last = time_predict_last_const;
                                        state_out = kf_output.x_;
                                        // state_out.rot = state_out.rot; //.normalized().toRotationMatrix();
                                        // state_out.rot.normalize();
                                        // state_out.pos = state_out.pos;
                                        // state_out.vel = state_out.vel;
                                        p_gnss->processGNSS(gnss_cur, state_out);
                                        if (p_gnss->gnss_ready)
                                        {
                                            // printf("time gnss ready: %f \n", time_predict_last_const);
                                            Eigen::Vector3d pos_enu;
                                            if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                            // sensor_msgs::NavSatFix gnss_lla_msg;
                                            // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                            // gnss_lla_msg.header.frame_id = "camera_init";
                                            // gnss_lla_msg.latitude = pos_enu(0);
                                            // gnss_lla_msg.longitude = pos_enu(1);
                                            // gnss_lla_msg.altitude = pos_enu(2);
                                            // pub_gnss_lla.publish(gnss_lla_msg);
                                        }
                                    }
                                    p_gnss->gnss_msg.pop();
                                    if(!p_gnss->gnss_msg.empty())
                                    {
                                        gnss_cur = p_gnss->gnss_msg.front();
                                    }
                                    else
                                    {
                                        break;
                                    }
                                }
                            }
                            if (flg_reset)
                            {
                                break;
                            }
                            angvel_avr<<imu_next.angular_velocity.x, imu_next.angular_velocity.y, imu_next.angular_velocity.z;
                            acc_avr   <<imu_next.linear_acceleration.x, imu_next.linear_acceleration.y, imu_next.linear_acceleration.z;

                            /*** covariance update ***/
                            double dt = imu_next.header.stamp.toSec() - time_predict_last_const;
                            time_predict_last_const = imu_next.header.stamp.toSec(); 
                            double dt_cov = imu_next.header.stamp.toSec() - time_update_last; 

                            if (dt_cov > 0.0)
                            {
                                time_update_last = imu_next.header.stamp.toSec();

                                kf_output.predict(dt_cov, Q_output, input_in, false, true);
                            }
                            kf_output.predict(dt, Q_output, input_in, true, false);
                            kf_output.update_iterated_dyn_share_IMU();
                            imu_deque.pop_front();
                            if (imu_deque.empty()) break;
                            imu_last = imu_next;
                            imu_next = *(imu_deque.front());
                            imu_comes = time_current >= imu_next.header.stamp.toSec();
                        }
                    }
                    if (flg_reset)
                    {
                        break;
                    }
                    if (!p_gnss->gnss_msg.empty() && GNSS_ENABLE)
                    {
                        gnss_cur = p_gnss->gnss_msg.front();
                        // printf("%f, %f, %f\n", time2sec(gnss_cur[0]->time), time_diff_gnss_local, time_predict_last_const);
                        while ( time2sec(gnss_cur[0]->time) - time_diff_gnss_local < time_predict_last_const)
                        {
                            p_gnss->gnss_msg.pop();
                            if(!p_gnss->gnss_msg.empty())
                            {
                                gnss_cur = p_gnss->gnss_msg.front();
                            }
                            else
                            {
                                break;
                            }
                        }
                        if (p_gnss->gnss_msg.empty()) break;
                        while (time_current >= time2sec(gnss_cur[0]->time) - time_diff_gnss_local && time2sec(gnss_cur[0]->time) - time_diff_gnss_local >= time_predict_last_const)
                        {
                            double dt = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_predict_last_const;
                            double dt_cov = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_update_last;
                            // cout << "check gnss ready:" << p_gnss->gnss_ready << endl;
                            if (p_gnss->gnss_ready)
                            {
                                if (dt_cov > 0.0)
                                {
                                    kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                }
                                kf_output.predict(dt, Q_output, input_in, true, false);

                                // p_gnss->pre_integration->push_back(dt, kf_output.x_.acc + kf_output.x_.ba, kf_output.x_.omg + kf_output.x_.bg); // acc_avr, angvel_avr); 
                                // p_gnss->processIMUOutput(dt, kf_output.x_.acc, kf_output.x_.omg);

                                time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                time_update_last = time_predict_last_const;
                                p_gnss->processGNSS(gnss_cur, kf_output.x_);
                                p_gnss->sqrt_lidar = navigationSqrtInformation();
                                // p_gnss->sqrt_lidar *= 0.002;
                                update_gnss = p_gnss->Evaluate(kf_output.x_);
                                if (!p_gnss->gnss_ready)
                                {
                                    flg_reset = true;
                                    p_gnss->gnss_msg.pop();
                                    if(!p_gnss->gnss_msg.empty())
                                    {
                                        gnss_cur = p_gnss->gnss_msg.front();
                                    }
                                    break; // ?
                                }

                                if (update_gnss &&
                                    p_gnss->enable_backend_to_frontend_feedback)
                                {
                                    state_output out_state = kf_output.x_;
                                    kf_output.update_iterated_dyn_share_GNSS();
                                    // reset_cov_output(kf_output.P_);
                                    Eigen::Vector3d pos_enu;
                                    if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                    // sensor_msgs::NavSatFix gnss_lla_msg;
                                    // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                    // gnss_lla_msg.header.frame_id = "camera_init";
                                    // gnss_lla_msg.latitude = pos_enu(0);
                                    // gnss_lla_msg.longitude = pos_enu(1);
                                    // gnss_lla_msg.altitude = pos_enu(2);
                                    // pub_gnss_lla.publish(gnss_lla_msg);
                                    if ((out_state.pos - kf_output.x_.pos).norm() > 0.1 && pose_graph_key_pose.size() > 4)
                                    {                                         
                                        curvefitter::PoseData pose_data;
                                        pose_data.timestamp = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                        map_time = pose_data.timestamp;
                                        // pose_time_vector.push_back(pose_data.timestamp);
                                        pose_data.orientation = Sophus::SO3d(Eigen::Quaterniond(kf_output.x_.rot).normalized().toRotationMatrix());
                                        pose_data.position = kf_output.x_.pos;
                                        if (map_time > pose_graph_key_pose.back().timestamp) // + 1e-9)
                                        {
                                            pose_time_vector.push_back(pose_data.timestamp);
                                            pose_graph_key_pose.emplace_back(pose_data);
                                        }
                                        else
                                        // else if (map_time == pose_time_vector.back())
                                        {
                                            pose_data.timestamp = pose_graph_key_pose.back().timestamp;
                                            pose_graph_key_pose.back() = pose_data;
                                        }
                                        // pose_graph_key_pose.emplace_back(pose_data);
                                        traj_manager->SetTrajectory(std::make_shared<curvefitter::Trajectory<4> >(0.025));
                                        traj_manager->FitCurve(pose_graph_key_pose[0].orientation.unit_quaternion(), pose_graph_key_pose[0].position, pose_time_vector[0], pose_time_vector.back(), pose_graph_key_pose);
                                        updatedmap.resize(points_num);
                                        updatedmap = traj_manager->GetUpdatedMapPoints(pose_time_vector, LiDAR_points);
                                        ivox_last_->AddPoints(updatedmap);
                                        ivox_->grids_map_ = ivox_last_->grids_map_;
                                    }
                                    else
                                    {
                                        ivox_last_->grids_map_ = ivox_->grids_map_;
                                    }
                                    traj_manager->ResetTrajectory(pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                                }
                            }
                            else
                            {
                                if (dt_cov > 0.0)
                                {
                                    kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                }
                                kf_output.predict(dt, Q_output, input_in, true, false);
                                time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                time_update_last = time_predict_last_const;
                                state_out = kf_output.x_;
                                // state_out.rot = state_out.rot; //.normalized().toRotationMatrix();
                                // state_out.rot.normalize();
                                // state_out.pos = state_out.pos;
                                // state_out.vel = state_out.vel;
                                p_gnss->processGNSS(gnss_cur, state_out);
                                if (p_gnss->gnss_ready)
                                {
                                    // printf("time gnss ready: %f \n", time_predict_last_const);
                                    Eigen::Vector3d pos_enu;
                                    if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                    // sensor_msgs::NavSatFix gnss_lla_msg;
                                    // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                    // gnss_lla_msg.header.frame_id = "camera_init";
                                    // gnss_lla_msg.latitude = pos_enu(0);
                                    // gnss_lla_msg.longitude = pos_enu(1);
                                    // gnss_lla_msg.altitude = pos_enu(2);
                                    // pub_gnss_lla.publish(gnss_lla_msg);
                                }
                            }
                            p_gnss->gnss_msg.pop();
                            if(!p_gnss->gnss_msg.empty())
                            {
                                gnss_cur = p_gnss->gnss_msg.front();
                            }
                            else
                            {
                                break;
                            }
                        }
                    }
                    if (flg_reset)
                    {
                        break;
                    }
                    double dt = time_current - time_predict_last_const;
                    // double propag_state_start = omp_get_wtime();
                    if(!prop_at_freq_of_imu)
                    {
                        double dt_cov = time_current - time_update_last;
                        if (dt_cov > 0.0)
                        {
                            kf_output.predict(dt_cov, Q_output, input_in, false, true);
                            time_update_last = time_current;   
                        }
                    }
                    // if (dt > 0.0)
                    {
                    kf_output.predict(dt, Q_output, input_in, true, false);
                    time_predict_last_const = time_current;
                    if (feats_down_size < 1)
                    {
                        ROS_WARN("No point, skip this scan!\n");
                        idx += time_seq[k];
                        continue;
                    }
                    if (!kf_output.update_iterated_dyn_share_modified()) 
                    {
                        idx = idx+time_seq[k];
                        continue;
                    }
                    }
                    // else
                    // {
                    //     idx = idx+time_seq[k];
                    //     continue;
                    // }
                    
                    // solve_start = omp_get_wtime();
                        
                    if (publish_odometry_without_downsample)
                    {
                        /******* Publish odometry *******/

                        publish_odometry(pubOdomAftMapped);
                        if (runtime_pos_log)
                        {
                            euler_cur = SO3ToEuler(kf_output.x_.rot);
                            fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << kf_output.x_.pos.transpose() << " " << euler_cur.transpose() << " " << kf_output.x_.vel.transpose() \
                            <<" "<<kf_output.x_.omg.transpose()<<" "<<kf_output.x_.acc.transpose()<<" "<<kf_output.x_.gravity.transpose()<<" "<<kf_output.x_.bg.transpose()<<" "<<kf_output.x_.ba.transpose() << endl;
                        }
                    }
                    std::vector<Eigen::Vector3d> lidarpoints;
                    for (int j = 0; j < time_seq[k]; j++)
                    {
                        PointType &point_body_j  = feats_down_body->points[idx+j+1];
                        PointType &point_world_j = feats_down_world->points[idx+j+1];
                        pointBodyToWorld(&point_body_j, &point_world_j);
                    if (GNSS_ENABLE)
                        lidarpoints.push_back(pimu_list[idx+j+1]); // (Eigen::Vector3d(point_body_j.x, point_body_j.y, point_body_j.z));
                    }
                    if (GNSS_ENABLE)
                    {
                        if (pose_graph_key_pose.empty()){
                            traj_manager->AddGraphPose(Eigen::Quaterniond(kf_output.x_.rot).normalized(), kf_output.x_.pos, lidarpoints, time_current, pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                        }else
                        {
                            if (time_current > pose_graph_key_pose.back().timestamp && lidarpoints.size() > 0)
                                traj_manager->AddGraphPose(Eigen::Quaterniond(kf_output.x_.rot).normalized(), kf_output.x_.pos, lidarpoints, time_current, pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                        }
                    }
                    idx += time_seq[k];
                }
                }
                else
                {
                    if (GNSS_ENABLE)  p_gnss->nolidar_cur = true;
                    if (!imu_deque.empty())
                    { 
                        imu_last = imu_next;
                        imu_next = *(imu_deque.front());

                    while (imu_next.header.stamp.toSec() > time_current && ((imu_next.header.stamp.toSec() < imu_first_time + lidar_time_inte && nolidar) || (imu_next.header.stamp.toSec() < Measures.lidar_beg_time + lidar_time_inte && !nolidar)))
                    { // >= ?
                        if (is_first_frame)
                        {
                            if (!nolidar && GNSS_ENABLE) //std::vector<Eigen::Vector3d>().swap(p_gnss->norm_vec_holder);
                            {p_gnss->p_assign->process_feat_num = 0;
                            p_gnss->norm_vec_num = 0;}

                            if (!p_gnss->gnss_msg.empty() && GNSS_ENABLE)
                            {
                                gnss_cur = p_gnss->gnss_msg.front();
                                double front_gnss_ts = time2sec(gnss_cur[0]->time); // take time
                                time_current = front_gnss_ts - time_diff_gnss_local;
                                while (imu_next.header.stamp.toSec() < time_current) // 0.05
                                {
                                    ROS_WARN("throw IMU, only should happen at the beginning 2510");
                                    imu_deque.pop_front();
                                    if (imu_deque.empty()) break;
                                    imu_last = imu_next;
                                    imu_next = *(imu_deque.front()); // could be used to initialize
                                }
                                if (imu_deque.empty()) break;
                            }
                            else
                            {
                                if (nolidar)
                                {
                                    while (imu_next.header.stamp.toSec() < imu_first_time + lidar_time_inte)
                                    {
                                        // meas.imu.emplace_back(imu_deque.front()); should add to initialization
                                        imu_deque.pop_front();
                                        if(imu_deque.empty()) break;
                                        imu_last = imu_next;
                                        imu_next = *(imu_deque.front()); // could be used to initialize
                                    }
                                    // if (imu_deque.empty()) break;
                                }
                                else
                                {
                                    while (imu_next.header.stamp.toSec() < Measures.lidar_beg_time + lidar_time_inte)
                                    {
                                        // meas.imu.emplace_back(imu_deque.front()); should add to initialization
                                        imu_deque.pop_front();
                                        if(imu_deque.empty()) break;
                                        imu_last = imu_next;
                                        imu_next = *(imu_deque.front());
                                    }
                                }
                                break;
                            }
                            angvel_avr<<imu_last.angular_velocity.x, imu_last.angular_velocity.y, imu_last.angular_velocity.z;
                            if (nolidar) kf_output.x_.omg = angvel_avr;
                                            
                            acc_avr   <<imu_last.linear_acceleration.x, imu_last.linear_acceleration.y, imu_last.linear_acceleration.z;
                            time_current = imu_next.header.stamp.toSec();

                            time_update_last = time_current;
                            time_predict_last_const = time_current;
                            acc_avr_norm = acc_avr * G_m_s2 / acc_norm;
                            if (GNSS_ENABLE)
                            {
                            p_gnss->pre_integration->repropagate(kf_output.x_.ba, kf_output.x_.bg);
                            p_gnss->pre_integration->setacc0gyr0(acc_avr_norm, angvel_avr); 
                            }

                            {
                                is_first_frame = false;
                            }
                        }
                        time_current = imu_next.header.stamp.toSec();

                        if (!is_first_frame)
                        {
                        if (!p_gnss->gnss_msg.empty() && GNSS_ENABLE)
                        {
                            gnss_cur = p_gnss->gnss_msg.front();
                            while (time2sec(gnss_cur[0]->time) - time_diff_gnss_local <= time_predict_last_const)
                            {
                                p_gnss->gnss_msg.pop();
                                if(!p_gnss->gnss_msg.empty())
                                {
                                    gnss_cur = p_gnss->gnss_msg.front();
                                }
                                else
                                {
                                    break;
                                }
                            }
                            if (p_gnss->gnss_msg.empty()) break;
                        while ((time_current > time2sec(gnss_cur[0]->time) - time_diff_gnss_local) && (time2sec(gnss_cur[0]->time) - time_diff_gnss_local > time_predict_last_const))
                        {
                            double dt = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_predict_last_const;
                            double dt_cov = time2sec(gnss_cur[0]->time) - time_diff_gnss_local - time_update_last;

                            if (p_gnss->gnss_ready)
                            {
                                if (dt_cov > 0.0)
                                {
                                    // kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                    time_update_last = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                }
                                // kf_output.predict(dt, Q_output, input_in, true, false);
                                p_gnss->pre_integration->push_back(dt, acc_avr_norm, angvel_avr); //acc_avr_norm, angvel_avr); 
                                // change to state_const.omg and state_const.acc? 
                                time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                p_gnss->processGNSS(gnss_cur, kf_output.x_);
                                if (!nolidar)
                                {
                                    p_gnss->sqrt_lidar = navigationSqrtInformation();
                                }
                                update_gnss = p_gnss->Evaluate(kf_output.x_); 
                                if (!p_gnss->gnss_ready)
                                {
                                    flg_reset = true;
                                    p_gnss->gnss_msg.pop();
                                    if(!p_gnss->gnss_msg.empty())
                                    {
                                        gnss_cur = p_gnss->gnss_msg.front();
                                    }
                                    break; // ?
                                }
                                if (update_gnss)
                                {
                                    if (!nolidar &&
                                        p_gnss->enable_backend_to_frontend_feedback)
                                    {
                                        state_output out_state = kf_output.x_;
                                        kf_output.update_iterated_dyn_share_GNSS();
                                        // reset_cov_output(kf_output.P_);
                                        if ((out_state.pos - kf_output.x_.pos).norm() > 0.1 && pose_graph_key_pose.size() > 4)
                                        {                                    
                                            curvefitter::PoseData pose_data;
                                            pose_data.timestamp = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                            map_time = pose_data.timestamp;
                                            // pose_time_vector.push_back(pose_data.timestamp);
                                            pose_data.orientation = Sophus::SO3d(Eigen::Quaterniond(kf_output.x_.rot).normalized().toRotationMatrix());
                                            pose_data.position = kf_output.x_.pos;
                                            if (map_time > pose_graph_key_pose.back().timestamp) // + 1e-9)
                                            {
                                                pose_time_vector.push_back(pose_data.timestamp);
                                                pose_graph_key_pose.emplace_back(pose_data);
                                            }
                                            // else if (map_time == pose_time_vector.back())
                                            else
                                            {
                                                pose_data.timestamp = pose_graph_key_pose.back().timestamp;
                                                pose_graph_key_pose.back() = pose_data;
                                            }
                                            // pose_graph_key_pose.emplace_back(pose_data);
                                            // curvefitter::Trajectory<4> traj(0.1);
                                            // std::shared_ptr<curvefitter::Trajectory<4> > Traj_ptr = std::make_shared<curvefitter::Trajectory<4> >(traj);  
                                            traj_manager->SetTrajectory(std::make_shared<curvefitter::Trajectory<4> >(0.025));
                                            traj_manager->FitCurve(pose_graph_key_pose[0].orientation.unit_quaternion(), pose_graph_key_pose[0].position, pose_time_vector[0], pose_time_vector.back(), pose_graph_key_pose);
                                            updatedmap.resize(points_num);
                                            updatedmap = traj_manager->GetUpdatedMapPoints(pose_time_vector, LiDAR_points);
                                            ivox_last_->AddPoints(updatedmap);
                                            ivox_->grids_map_ = ivox_last_->grids_map_;
                                            // for (auto &t : ivox_last_->grids_map_)
                                            // {
                                                // (ivox_->grids_map_[t.first]) = (t.second);
                                            // }
                                            // ivox_ = std::make_shared<IVoxType>(*ivox_last_);
                                        }
                                        else
                                        {
                                            ivox_last_->grids_map_ = ivox_->grids_map_;
                                        }
                                        traj_manager->ResetTrajectory(pose_graph_key_pose, pose_time_vector, LiDAR_points, points_num);
                                    }
                                    Eigen::Vector3d pos_enu;
                                    if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                    // sensor_msgs::NavSatFix gnss_lla_msg;
                                    // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                    // gnss_lla_msg.header.frame_id = "camera_init";
                                    // gnss_lla_msg.latitude = pos_enu(0);
                                    // gnss_lla_msg.longitude = pos_enu(1);
                                    // gnss_lla_msg.altitude = pos_enu(2);
                                    // pub_gnss_lla.publish(gnss_lla_msg);
                                }
                            }
                            else
                            {
                                if (dt_cov > 0.0)
                                {
                                    // kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                    time_update_last = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                }
                                // kf_output.predict(dt, Q_output, input_in, true, false);
                                time_predict_last_const = time2sec(gnss_cur[0]->time) - time_diff_gnss_local;
                                p_gnss->processGNSS(gnss_cur, kf_output.x_);
                                if (p_gnss->gnss_ready)
                                {
                                    Eigen::Vector3d pos_enu;
                                    if (!runtime_pos_log) cout_state_to_file(pos_enu);
                                    // printf("time gnss ready: %f \n", time_predict_last_const);
                                    // sensor_msgs::NavSatFix gnss_lla_msg;
                                    // gnss_lla_msg.header.stamp = ros::Time().fromSec(time_current);
                                    // gnss_lla_msg.header.frame_id = "camera_init";
                                    // gnss_lla_msg.latitude = pos_enu(0);
                                    // gnss_lla_msg.longitude = pos_enu(1);
                                    // gnss_lla_msg.altitude = pos_enu(2);
                                    // pub_gnss_lla.publish(gnss_lla_msg);
                                    if (nolidar)
                                    {
                                        // Eigen::Matrix3d R_enu_local_;
                                        // R_enu_local_ = Eigen::AngleAxisd(p_gnss->yaw_enu_local, Eigen::Vector3d::UnitZ());
                                        kf_output.x_.pos = p_gnss->p_assign->isamCurrentEstimate.at<gtsam::Vector12>(F(p_gnss->frame_num-1)).segment<3>(0); // p_gnss->anc_ecef - p_gnss->R_ecef_enu * R_enu_local_ * state_const.rot_end * p_gnss->Tex_imu_r;
                                        kf_output.x_.rot = p_gnss->p_assign->isamCurrentEstimate.at<gtsam::Rot3>(R(p_gnss->frame_num-1)).matrix(); // p_gnss->R_ecef_enu * R_enu_local_ * state_const.rot_end;
                                        // kf_output.x_.rot.normalize();
                                        kf_output.x_.vel = p_gnss->p_assign->isamCurrentEstimate.at<gtsam::Vector12>(F(p_gnss->frame_num-1)).segment<3>(3); // p_gnss->R_ecef_enu * R_enu_local_ * state_const.vel_end; // Eigen::Vector3d::Zero(); // R_ecef_enu * state.vel_end;
                                        kf_output.x_.ba = Eigen::Vector3d::Zero(); // R_ecef_enu * state.vel_end;
                                        kf_output.x_.bg = Eigen::Vector3d::Zero(); // R_ecef_enu * state.vel_end;
                                        kf_output.x_.omg = Eigen::Vector3d::Zero(); // R_ecef_enu * state.vel_end;
                                        kf_output.x_.gravity = p_gnss->R_ecef_enu * kf_output.x_.gravity; // * R_enu_local_ 
                                        kf_output.x_.acc = kf_output.x_.rot.transpose() * (-kf_output.x_.gravity); // R_ecef_enu * state.vel_end;.conjugate().normalized()
                                        
                                        kf_output.P_ = Eigen::Matrix<double, STATE_OUTPUT_DOF, STATE_OUTPUT_DOF>::Identity() * INIT_COV;
                                    }
                                }
                            }
                            p_gnss->gnss_msg.pop();
                            if(!p_gnss->gnss_msg.empty())
                            {
                                gnss_cur = p_gnss->gnss_msg.front();
                            }
                            else
                            {
                                break;
                            }
                        }
                        }
                        if (flg_reset)
                        {
                            break;
                        }
                        double dt = time_current - time_predict_last_const;
                        {
                            double dt_cov = time_current - time_update_last;
                            if (dt_cov > 0.0)
                            {
                                // kf_output.predict(dt_cov, Q_output, input_in, false, true);
                                time_update_last = time_current;
                            }
                            // kf_output.predict(dt, Q_output, input_in, true, false);
                            if (GNSS_ENABLE)   p_gnss->pre_integration->push_back(dt, acc_avr_norm, angvel_avr); // acc_avr_norm, angvel_avr); // 
                        }

                        time_predict_last_const = time_current;

                        angvel_avr<<imu_next.angular_velocity.x, imu_next.angular_velocity.y, imu_next.angular_velocity.z;
                        if (nolidar) kf_output.x_.omg = angvel_avr;
                        acc_avr   <<imu_next.linear_acceleration.x, imu_next.linear_acceleration.y, imu_next.linear_acceleration.z; 
                        acc_avr_norm = acc_avr * G_m_s2 / acc_norm;
                        kf_output.update_iterated_dyn_share_IMU();
                        imu_deque.pop_front();
                        if (imu_deque.empty()) break;
                        imu_last = imu_next;
                        imu_next = *(imu_deque.front());
                    }
                    else
                    {
                        imu_deque.pop_front();
                        if (imu_deque.empty()) break;
                        imu_last = imu_next;
                        imu_next = *(imu_deque.front());
                    }
                    }
                    }
                }
            }
            
            /******* Publish odometry downsample *******/
            if (!publish_odometry_without_downsample)
            {
                publish_odometry(pubOdomAftMapped);
            }

            /*** add the feature points to map ***/
            if(feats_down_size > 4)
            {
                MapIncremental();
            }

            t5 = omp_get_wtime();
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFullRes);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFullRes_body);
            if (GNSS_ENABLE && p_gnss->rtk_satellite_visualization)
            {
                const Eigen::Vector3d gnss_antenna_local =
                    kf_output.x_.pos + kf_output.x_.rot * p_gnss->Tex_imu_r;
                publishRtkSatellites(rtk_satellite_pub, *p_gnss, ivox_.get(),
                                     gnss_antenna_local, lidar_end_time);
            }
            writeStateEstimate(lidar_end_time, kf_output.x_,
                               p_gnss.get(),
                               GNSS_ENABLE && update_gnss &&
                               std::abs((p_gnss->last_gnss_time -
                                         time_diff_gnss_local) -
                                        lidar_end_time) <=
                                   p_gnss->gnss_sample_period);
            
            /*** Debug variables Logging ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                s_plot[time_log_counter] = t5 - t0;
                s_plot3[time_log_counter] = aver_time_consu;
                time_log_counter ++;
                if (!publish_odometry_without_downsample)
                {
                    {
                        {
                            Eigen::Matrix3d R_enu_local_;
                            Eigen::Vector3d pos_r = kf_output.x_.rot * p_gnss->Tex_imu_r + kf_output.x_.pos; // .normalized()
                            time_frame.push_back(lidar_end_time); //(time_predict_last_const);
                            est_poses.push_back(pos_r);
                        }
                        euler_cur = SO3ToEuler(kf_output.x_.rot);
                        fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << kf_output.x_.pos.transpose() << " " << euler_cur.transpose() << " " << kf_output.x_.vel.transpose() \
                        <<" "<<state_out.omg.transpose()<<" "<<state_out.acc.transpose()<<" "<<state_out.gravity.transpose()<<" "<<state_out.bg.transpose()<<" "<<state_out.ba.transpose() << endl;
                    }
                }
            }
        }
        status = ros::ok();
        loop_rate.sleep();
    }
    fout_out.close();
    fout_state.close();
    fout_rtk_pvt.close();
    //--------------------------save map-----------------------------------
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }
    // if (GNSS_ENABLE)
    {
        Eigen::Matrix3d enu_rot = ecef2rotation(first_pvt_used);
        for (int i = 0; i < time_frame.size(); i++)
        {
            // Eigen::Vector3d euler_ext = SO3ToEuler(local_rots[i]);
            {
                fout_global << setw(20) << time_frame[i] - time_frame[0] << " " << est_poses[i].transpose() << endl; // << " " << local_poses[i].transpose() << " " << euler_ext.transpose() << endl; //"\n"; // p_gnss->pvt_time[0] + 18.0
                // fout_global << setw(20) << time_frame[i] - ppp_ecef[0][0] + 18.0 << " " << est_poses[i].transpose() << endl; //"\n"; // p_gnss->pvt_time[0] + 18.0
            }
            // printf("time: %f, pos: %f %f %f\n", ppp_ecef[0][0] + 18.0, est_poses[i](0), est_poses[i](1), est_poses[i](2));
            // Eigen::Vector3d euler_ext = SO3ToEuler(local_rots[i]);
        }
        fout_global.close();
    }

    for (int i = 0; i < p_gnss->pvt_time.size(); i++)
    {
        fout_rtk << setw(20) << p_gnss->pvt_time[i] - p_gnss->pvt_time[0] << " " << p_gnss->pvt_holder[i].transpose() << " " << p_gnss->diff_holder[i] << " " << p_gnss->float_holder[i] << endl; // "\n";
    }
    fout_rtk.close();
    #ifdef process_ppp
    for (int i = 0; i < ppp_ecef.size(); i++)
    {
        Eigen::Vector3d pos_enu = ecef2enu(p_gnss->first_lla_pvt, ppp_ecef[i].segment<3>(1) - p_gnss->first_xyz_ecef_pvt);
        fout_ppp << setw(20) << ppp_ecef[i][0] - ppp_ecef[0][0] << " " << pos_enu.transpose() << endl;
    }
    fout_ppp.close();
    #endif
    
    return 0;
}
