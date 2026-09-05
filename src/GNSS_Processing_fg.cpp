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

#include "GNSS_Processing_fg.h"
#include "LambdaAmbiguityResolver.h"
#include "RtkSignalUtils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>

namespace
{
const char *rtkBandName(RtkSignalBand band)
{
  return band == RtkSignalBand::Primary ? "L1/primary" :
         band == RtkSignalBand::Secondary ? "L2/E5b/B2" :
         band == RtkSignalBand::L5 ? "L5/E5a/B2a" :
         band == RtkSignalBand::Extra ? "E6/B3/G3" :
         band == RtkSignalBand::Wide ? "E5ab/B2ab" : "unsupported";
}

const char *rtkSystemName(uint32_t system)
{
  return system == SYS_GPS ? "GPS" :
         system == SYS_GLO ? "GLONASS" :
         system == SYS_GAL ? "Galileo" :
         system == SYS_BDS ? "BeiDou" : "UNKNOWN";
}

bool isRtkDiagnosticEpoch(size_t epoch, int interval)
{
  return epoch <= 3 || interval <= 1 ||
         epoch % static_cast<size_t>(interval) == 0;
}

EphemBasePtr closestVisualizationEphemeris(const GNSSAssignment &assignment,
                                           const ObsPtr &observation)
{
  if (!observation) return EphemBasePtr();
  const auto &ephemerides = assignment.ephem_from_rinex
      ? assignment.sat2ephem_rnx : assignment.sat2ephem;
  const auto &time_indices = assignment.ephem_from_rinex
      ? assignment.sat2time_index_rnx : assignment.sat2time_index;
  const auto ephemeris_it = ephemerides.find(observation->sat);
  const auto time_it = time_indices.find(observation->sat);
  if (ephemeris_it == ephemerides.end() || time_it == time_indices.end())
    return EphemBasePtr();

  const double observation_time = time2sec(observation->time);
  double closest_delta = EPH_VALID_SECONDS;
  size_t closest_index = 0;
  bool found = false;
  for (const auto &entry : time_it->second)
  {
    const double delta = std::abs(entry.first - observation_time);
    if (delta < closest_delta)
    {
      closest_delta = delta;
      closest_index = entry.second;
      found = true;
    }
  }
  if (!found || closest_index >= ephemeris_it->second.size())
    return EphemBasePtr();
  return ephemeris_it->second[closest_index];
}

Eigen::Vector3d visualizationSatelliteEcef(const ObsPtr &observation,
                                           const EphemBasePtr &ephemeris)
{
  if (!observation || !ephemeris) return Eigen::Vector3d::Zero();
  if (satsys(observation->sat, nullptr) == SYS_GLO)
  {
    const GloEphemPtr glo_ephemeris =
        std::dynamic_pointer_cast<GloEphem>(ephemeris);
    return glo_ephemeris
        ? geph2pos(observation->time, glo_ephemeris, nullptr)
        : Eigen::Vector3d::Zero();
  }
  const EphemPtr broadcast_ephemeris =
      std::dynamic_pointer_cast<Ephem>(ephemeris);
  return broadcast_ephemeris
      ? eph2pos(observation->time, broadcast_ephemeris, nullptr)
      : Eigen::Vector3d::Zero();
}

bool sanitizeFrontendCovariance(Eigen::Matrix<double, 9, 9> &covariance,
                                double maximum_variance)
{
  if (!covariance.allFinite() || maximum_variance <= 0.0) return false;
  covariance = 0.5 * (covariance + covariance.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> solver(covariance);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    return false;
  const auto eigenvalues = solver.eigenvalues().cwiseMax(1.0e-9)
                               .cwiseMin(maximum_variance);
  covariance = solver.eigenvectors() * eigenvalues.asDiagonal() *
               solver.eigenvectors().transpose();
  return covariance.allFinite();
}

}  // namespace

// Processing order:
//   processGNSS -> GNSSLIAlign (until initialized)
//   Evaluate -> initializeFrameEstimate -> AddFactor -> runISAM2opt
//            -> attemptIntegerAmbiguityResolution -> updateStateFromEstimate

// --------------------------------------------------------------------------
// Lifecycle and input-buffer management
// --------------------------------------------------------------------------

GNSSProcess::GNSSProcess()
    : diff_t_gnss_local(0.0)
{
  Reset();
  // initNoises();
}

GNSSProcess::~GNSSProcess() {}

void GNSSProcess::clearGnssBuffer(size_t index)
{
  gnss_meas_buf[index].clear();
  gnss_ephem_buf[index].clear();
}

void GNSSProcess::shiftInitializationWindow(size_t first_index)
{
  // Retain only the continuous suffix after a bad initialization epoch/gap.
  const size_t retained = wind_size + 1 - first_index;
  for (size_t destination = 0; destination < retained; ++destination)
  {
    const size_t source = destination + first_index;
    gnss_meas_buf[destination] = std::move(gnss_meas_buf[source]);
    gnss_ephem_buf[destination] = std::move(gnss_ephem_buf[source]);
    rot_window[destination] = rot_window[source];
    pos_window[destination] = pos_window[source];
    vel_window[destination] = vel_window[source];
    omg_window[destination] = omg_window[source];
    pos_ecef_window[destination] = pos_ecef_window[source];
  }
  frame_count = static_cast<int>(retained);
  for (size_t index = retained; index < static_cast<size_t>(wind_size + 1); ++index)
  {
    clearGnssBuffer(index);
  }
}

int GNSSProcess::firstValidClockBias(const Eigen::Matrix<double, 7, 1> &rough_xyzt) const
{
  for (int index = 0; index < 4; ++index)
  {
    if (std::abs(rough_xyzt(3 + index)) > 0.0)
    {
      return index;
    }
  }
  return -1;
}

void GNSSProcess::Reset()
{
  ROS_WARN("Reset GNSSProcess");
  // Clear both the legacy time-differenced carrier history and GNSS window.
  std::map<sat_first, std::map<uint32_t, double[6]>> empty_map_c;
  sat2cp.swap(empty_map_c);
  // sat2time_index.swap(empty_map_i);
  // sat2ephem.swap(empty_map_e);
  for (size_t i = 0; i < GNSS_ALIGNMENT_WINDOW_MAX+1; i++)
  {
    std::vector<ObsPtr> empty_vec_o;
    std::vector<EphemBasePtr> empty_vec_e;
    gnss_meas_buf[i].swap(empty_vec_o);
    gnss_ephem_buf[i].swap(empty_vec_e);
  }
  // PVT samples participate in lower_bound-based timestamp matching during
  // alignment. They must not survive a replay/reset: appending an earlier bag
  // timestamp to the old data would make pvt_time unsorted and could select a
  // stale position. File-backed GT is loaded after construction/reset.
  pvt_time.clear();
  pvt_holder.clear();
  diff_holder.clear();
  float_holder.clear();
  latest_rtk_pvt_time = std::numeric_limits<double>::quiet_NaN();
  latest_rtk_pvt_ecef = Eigen::Vector3d::Constant(
      std::numeric_limits<double>::quiet_NaN());
  latest_rtk_pvt_carr_soln = 0;
  latest_rtk_pvt_diff_soln = 0;
  latest_rtk_pvt_valid = false;
  first_lla_pvt.setZero();
  first_xyz_ecef_pvt.setZero();
  p_assign->change_ext = 1;
  std::map<uint32_t, uint32_t> empty_map_t;
  std::map<uint32_t, double> empty_map_st;
  p_assign->sat_track_status.swap(empty_map_t);
  p_assign->sat_track_time.swap(empty_map_st);
  p_assign->sat_track_last_time.swap(empty_map_st);
  p_assign->hatch_filter_meas.swap(empty_map_st);
  p_assign->last_cp_meas.swap(empty_map_st);
  p_assign->gtSAMgraph.resize(0); 
  p_assign->initialEstimate.clear();
  p_assign->isamCurrentEstimate.clear();
  p_assign->hatch_sum_d.clear();
  p_assign->hatch_sum_d2.clear();
  // p_assign->hatch_filter_meas = 0;
  // p_assign->last_cp = 0;
  // index_delete = 0;
  frame_delete = 0;
  p_assign->factor_id_frame.clear();
  id_accumulate = 0;
  ambiguities_.clear();
  provisional_ambiguities_.clear();
  satellite_health_.clear();
  cycle_slip_states_.clear();
  carrier_tracking_states_.clear();
  fixed_wide_lanes_.clear();
  reference_satellites_.clear();
  raw_satellite_directions_.clear();
  valid_satellite_directions_.clear();
  rtk_satellite_directions_.clear();
  nlos_blocked_satellites_.clear();
  latest_input_satellite_count_ = 0;
  latest_valid_satellite_count_ = 0;
  next_ambiguity_id_ = 0;
  rtk_dd_added_this_epoch_ = false;
  integer_solution_available = false;
  last_lambda_ratio = 0.0;
  last_lambda_gaussian_success_lower_bound = 0.0;
  last_lambda_cn_success_lower_bound = 0.0;
  rtk_synchronized_epochs = 0;
  rtk_base_epoch_misses = 0;
  rtk_zero_factor_epochs = 0;
  rtk_double_difference_factors = 0;
  rtk_secondary_factors = 0;
  rtk_l5_factors = 0;
  rtk_fix_attempts = 0;
  rtk_fix_successes = 0;
  rtk_float_ambiguity_count = 0;
  rtk_fixed_ambiguity_count = 0;
  rtk_solution_type = "STANDARD";
  ambiguity_fix_status = "NOT_ATTEMPTED";
  rtk_carrier_candidates_epoch = 0;
  rtk_carrier_accepted_epoch = 0;
  rtk_carrier_prefit_rejected_epoch = 0;
  rtk_carrier_health_rejected_epoch = 0;
  rtk_carrier_delayed_epoch = 0;
  rtk_mean_satellite_health_epoch = 1.0;
  frontend_measurement_covariance.setIdentity();
  frontend_measurement_covariance_valid = false;
  frame_num = 0;
  last_gnss_time = 0.0;
  first_gnss_time = 0.0;
  frame_count = 0;
  invalid_lidar = false;
  Rot_gnss_init.setIdentity();
  p_assign->process_feat_num = 0;
  gnss_ready = false;
  {
    // Reinitialize the IMU delta with zero biases; optimized biases will be
    // injected after the first no-LiDAR iSAM2 update.
    pre_integration->repropagate(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  }

  configureFixedLagSmoother();
}

double GNSSProcess::satelliteSlipFreeTrackingSeconds(
    uint32_t satellite) const
{
  double latest_timestamp = -std::numeric_limits<double>::infinity();
  for (const auto &entry : carrier_tracking_states_)
    if (entry.first.first == satellite)
      latest_timestamp = std::max(latest_timestamp,
                                  entry.second.last_timestamp);
  if (!std::isfinite(latest_timestamp)) return -1.0;

  double longest_seconds = -1.0;
  for (const auto &entry : carrier_tracking_states_)
  {
    if (entry.first.first != satellite ||
        std::abs(entry.second.last_timestamp - latest_timestamp) > 1.0e-3)
      continue;
    longest_seconds = std::max(
        longest_seconds,
        entry.second.last_timestamp - entry.second.arc_start_timestamp);
  }
  return longest_seconds < 0.0 ? -1.0 : longest_seconds;
}

void GNSSProcess::configureFixedLagSmoother()
{
  gtsam::ISAM2Params parameters;
  parameters.relinearizeThreshold = 0.1;
  parameters.relinearizeSkip = 5;
  parameters.findUnusedFactorSlots = true;
  const double lag_seconds = std::max(
      gnss_sample_period,
      static_cast<double>(std::max(1, delete_thred)) * gnss_sample_period);
  p_assign->smoother =
      std::make_shared<gtsam::IncrementalFixedLagSmoother>(lag_seconds,
                                                           parameters);
  ROS_INFO_STREAM("Configured IncrementalFixedLagSmoother: epochs="
                  << std::max(1, delete_thred)
                  << " lag_s=" << lag_seconds);
}

void GNSSProcess::inputIonoParams(double ts, const std::vector<double> &iono_params) 
{
  // The broadcast Klobuchar-style model is represented by exactly 8 values.
  if (iono_params.size() != 8)    return;

  // update ionosphere parameters
  std::vector<double> empty_vec_d;
  p_assign->latest_gnss_iono_params.swap(empty_vec_d);
  std::copy(iono_params.begin(), iono_params.end(), std::back_inserter(p_assign->latest_gnss_iono_params));
}

void GNSSProcess::inputpvt(double ts, double lat, double lon, double alt, int float_sol, int diff_sol) 
{
  if (!pvt_time.empty() && ts < pvt_time.back())
  {
    ROS_WARN_STREAM("PVT timestamp moved backward from " << pvt_time.back()
                    << " to " << ts
                    << "; clearing the alignment PVT buffer");
    pvt_time.clear();
    pvt_holder.clear();
    diff_holder.clear();
    float_holder.clear();
  }
  Eigen::Vector3d lla;
  lla << lat, lon, alt;
  if (pvt_time.empty())
  {
    first_lla_pvt = lla;
    first_xyz_ecef_pvt = geo2ecef(lla);
    // first_lla_pvt << 22.609671,114.017229,98.401000;
    // first_xyz_ecef_pvt << -2397684.725162,5380932.949883,2436910.600325;
    printf("first ecef xyz 3:%f,%f,%f\n",first_xyz_ecef_pvt(0),first_xyz_ecef_pvt(1),first_xyz_ecef_pvt(2));
    printf("first lla:%f,%f,%f\n",first_lla_pvt(0),first_lla_pvt(1),first_lla_pvt(2));
  }
  Eigen::Vector3d xyz_ecef = geo2ecef(lla);
  Eigen::Vector3d xyz_enu = ecef2enu(first_lla_pvt, xyz_ecef - first_xyz_ecef_pvt);
  pvt_time.push_back(ts);
  pvt_holder.push_back(xyz_enu);
  diff_holder.push_back(diff_sol);
  float_holder.push_back(float_sol);
}

void GNSSProcess::inputRtkPvtMeasurement(double ts, double lat, double lon,
                                         double alt, int carr_soln,
                                         int diff_soln)
{
  const Eigen::Vector3d lla(lat, lon, alt);
  const Eigen::Vector3d ecef = geo2ecef(lla);
  if (!std::isfinite(ts) || !ecef.allFinite())
  {
    ROS_WARN_THROTTLE(5.0, "Ignoring non-finite RTK-PVT measurement");
    return;
  }
  latest_rtk_pvt_time = ts;
  latest_rtk_pvt_ecef = ecef;
  latest_rtk_pvt_carr_soln = carr_soln;
  latest_rtk_pvt_diff_soln = diff_soln;
  latest_rtk_pvt_valid = true;
}

void GNSSProcess::inputlla(double ts, double lat, double lon, double alt) // 
{
  Eigen::Vector3d lla;
  lla << lat, lon, alt;
  if (lla_time.empty())
  {
    first_lla_lla = lla;
    first_xyz_ecef_lla = geo2ecef(lla);
  }
  Eigen::Vector3d xyz_ecef = geo2ecef(lla);
  Eigen::Vector3d xyz_enu = ecef2enu(first_lla_lla, xyz_ecef - first_xyz_ecef_lla);
  lla_time.push_back(ts);
  lla_holder.push_back(xyz_enu);
}

Eigen::Vector3d GNSSProcess::local2enu(Eigen::Matrix3d R_enu_local_, Eigen::Vector3d anc, Eigen::Vector3d &pos)
{
  Eigen::Vector3d enu_pos;
  if (!nolidar)
  {
    enu_pos = R_enu_local_ * pos; // - anc_local); // 

    // Eigen::Matrix3d R_ecef_enu_ = ecef2rotation(anc);
    // Eigen::Vector3d ecef_pos_ = anc + R_ecef_enu_ * enu_pos;
    Eigen::Vector3d ecef_pos_ = anc + enu_pos;
    // Eigen::Vector3d lla_pos = ecef2geo(first_xyz_enu_pvt);
    enu_pos = ecef2enu(first_lla_pvt, ecef_pos_ - first_xyz_ecef_pvt);
  }
  else
  {
    Eigen::Vector3d pos_r = pos;
    // Eigen::Vector3d lla_pos = ecef2geo(first_xyz_enu_pvt);
    enu_pos = ecef2enu(first_lla_pvt, pos_r - first_xyz_ecef_pvt);
  }
  return enu_pos;
}

void GNSSProcess::inputGNSSTimeDiff(const double t_diff) // 
{
    diff_t_gnss_local = t_diff;
}

bool GNSSProcess::loadBaseStationFile(const std::string &path)
{
  std::string error;
  if (!base_station_data_.load(path, error, base_carrier_std_cycles))
  {
    ROS_ERROR_STREAM("Base-station GNSS file rejected: " << error);
    return false;
  }
  ROS_INFO_STREAM(
      "[RTK-TIME] loaded base observations path=" << path
      << " rinex_time_system=" << base_station_data_.timeSystem()
      << " epochs=" << base_station_data_.epochCount()
      << " gpst_range=[" << std::fixed << std::setprecision(3)
      << base_station_data_.firstTimestamp() << ','
      << base_station_data_.lastTimestamp() << ']'
      << " base_ecef_m=[" << base_station_data_.ecefPosition().transpose()
      << "]");
  return true;
}

void GNSSProcess::processGNSS(const std::vector<ObsPtr> &gnss_meas, state_output &state)
{
  static size_t received_epoch_count = 0;
  ++received_epoch_count;
  // processGNSSBase performs observation quality filtering, ephemeris
  // association, satellite tracking, and Hatch pseudorange smoothing.
  std::vector<double>().swap(psr_meas_hatch_filter);
  std::vector<ObsPtr> valid_meas;
  std::vector<EphemBasePtr> valid_ephems;
  valid_ephems.clear();
  valid_meas.clear();
  std::set<uint32_t> input_satellites;
  for (const ObsPtr &observation : gnss_meas)
    if (observation) input_satellites.insert(observation->sat);
  latest_input_satellite_count_ = input_satellites.size();
  latest_valid_satellite_count_ = 0;
  if (gnss_meas.empty())  
  {
    raw_satellite_directions_.clear();
    valid_satellite_directions_.clear();
    if (gnss_ready)
    {
      clearGnssBuffer(0);
    }
    return;
  }

  if (gnss_ready)
  {
    // Convert the IMU origin to the GNSS antenna point before updating the
    // approximate ECEF position used by measurement preprocessing.
    Eigen::Vector3d pos_gnss = state.pos + state.rot * Tex_imu_r; // .normalized()
    updateGNSSStatistics(pos_gnss);
  }
  p_assign->processGNSSBase(gnss_meas, psr_meas_hatch_filter, valid_meas, valid_ephems, gnss_ready, ecef_pos, last_gnss_time);
  std::set<uint32_t> valid_satellites;
  for (const ObsPtr &observation : valid_meas)
    if (observation) valid_satellites.insert(observation->sat);
  latest_valid_satellite_count_ = valid_satellites.size();
  ROS_INFO_STREAM_THROTTLE(
      5.0, "GNSS/RTK runtime status: received epochs=" << received_epoch_count
           << ", input satellites=" << gnss_meas.size()
           << ", valid satellites=" << valid_meas.size()
           << ", graph initialized=" << (gnss_ready ? "yes" : "no")
           << ", synchronized base epochs=" << rtk_synchronized_epochs
           << ", DD factors=" << rtk_double_difference_factors);
  
  if (!gnss_ready)
  {
    // At least four satellites are required for coarse position/clock
    // initialization. Store synchronized antenna states so the coarse ECEF
    // anchor follows the graph's local-origin convention.
    if (valid_meas.size() < 4) return; // right or not? valid_meas.empty() || 
    {
      rot_window[frame_count] = state.rot; //.normalized().toRotationMatrix();
      pos_window[frame_count] = state.pos + state.rot * Tex_imu_r; // .normalized()
      Eigen::Matrix3d omg_skew;
      omg_skew << SKEW_SYM_MATRX(state.omg);
      vel_window[frame_count] = state.vel + state.rot * omg_skew * Tex_imu_r; // .normalized().toRotationMatrix()
      omg_window[frame_count] = state.omg;
      // vel_window[frame_count] = state.vel;
    }
    gnss_meas_buf[frame_count] = valid_meas; 
    gnss_ephem_buf[frame_count] = valid_ephems;
    frame_count ++;
    gnss_ready = GNSSLIAlign();
    if (gnss_ready)
    {
      ROS_INFO("GNSS Initialization is done");
      state_const_ = state;
      // state_const_last = state;
    }
  }
  else
  {  
    // After initialization only slot zero is used as the current epoch.
    gnss_meas_buf[0] = valid_meas; 
    gnss_ephem_buf[0] = valid_ephems;
  }

  if (gnss_ready && !nolidar)
  {
    updateRoverSatelliteDirections(gnss_meas, valid_meas, valid_ephems,
                                   state);
    updateSatelliteNlosStatus(state.pos + state.rot * Tex_imu_r);
  }
}

// --------------------------------------------------------------------------
// Incremental optimization and fixed-lag cleanup
// --------------------------------------------------------------------------

void GNSSProcess::runISAM2opt(void) //
{
  if (!p_assign->smoother)
    configureFixedLagSmoother();

  gtsam::FixedLagSmoother::KeyTimestampMap timestamps;
  for (const gtsam::Key key : p_assign->initialEstimate.keys())
    timestamps[key] = current_smoother_timestamp_;

  // E(0)/P(0) are persistent global alignment variables. Refreshing their
  // timestamp prevents the fixed-lag smoother from marginalizing them while
  // it summarizes old navigation states into linear marginal factors.
  if (p_assign->initialEstimate.exists(E(0)) ||
      p_assign->optimizer().valueExists(E(0)))
    timestamps[E(0)] = current_smoother_timestamp_;
  if (p_assign->initialEstimate.exists(P(0)) ||
      p_assign->optimizer().valueExists(P(0)))
    timestamps[P(0)] = current_smoother_timestamp_;

  // An ambiguity is persistent only for its current continuous arc. Stale
  // ambiguity variables retain their last timestamp and are marginalized.
  for (const auto &entry : ambiguities_)
  {
    const AmbiguityState &ambiguity = entry.second;
    if (rtkArcIsContinuous(ambiguity.last_timestamp,
                           current_smoother_timestamp_,
                           rtk_ambiguity_gap_tolerance))
      timestamps[ambiguity.key] = current_smoother_timestamp_;
  }

  p_assign->smoother->update(p_assign->gtSAMgraph,
                             p_assign->initialEstimate, timestamps);
  p_assign->gtSAMgraph.resize(0);
  p_assign->initialEstimate.clear();
  p_assign->isamCurrentEstimate = p_assign->smoother->calculateEstimate();

  // Retain the frame-index boundary only for legacy carrier-history indexing;
  // GTSAM variable marginalization itself is owned by the smoother.
  const size_t desired_frame_delete = frame_num > delete_thred
      ? static_cast<size_t>(frame_num - delete_thred) : 0;
  while (frame_delete < desired_frame_delete)
  {
    if (!p_assign->factor_id_frame.empty())
      p_assign->factor_id_frame.pop_front();
    ++frame_delete;
  }

  const bool check_state_epoch =
      rtk_debug_epoch_interval <= 1 ||
      frame_num % static_cast<size_t>(rtk_debug_epoch_interval) == 0;
  if (check_state_epoch && p_assign->isamCurrentEstimate.exists(E(0)))
  {
    const auto anchor = p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0));
  }
  if (nolidar) // || invalid_lidar)
  {
    // Continue IMU integration from the newly optimized accelerometer and
    // gyroscope biases.
    pre_integration->repropagate(p_assign->isamCurrentEstimate.at<gtsam::Vector12>(F(frame_num-1)).segment<3>(6),
                                p_assign->isamCurrentEstimate.at<gtsam::Vector12>(F(frame_num-1)).segment<3>(9));
  }
  pruneCarrierPhaseHistoryByFrame();
}

void GNSSProcess::pruneCarrierPhaseHistoryByFrame()
{
  while (!sat2cp.empty() && sat2cp.begin()->first.frame_num < frame_delete)
  {
    sat2cp.erase(sat2cp.begin());
  }
}

void GNSSProcess::pruneCarrierPhaseHistoryByTime(double time_current)
{
  while (!sat2cp.empty() &&
         time_current - sat2cp.begin()->first.timecur > gnss_cp_time_threshold)
  {
    sat2cp.erase(sat2cp.begin());
  }
}

// --------------------------------------------------------------------------
// GNSS/local-frame initialization
// --------------------------------------------------------------------------

bool GNSSProcess::GNSSLIAlign()
{
  // Use a full GNSS window for stable coarse position and receiver clock bias.
  if (frame_count < wind_size + 1) return false;
  
  for (uint32_t i = 0; i < wind_size; i++)
  {
    if (time2sec(gnss_meas_buf[i+1][0]->time) - time2sec(gnss_meas_buf[i][0]->time) > 15 * gnss_sample_period) // need IMU to prop
    {
      // Discard the discontinuous prefix but keep later usable epochs.
      // if (frame_count == wind_size + 1)
      // {
        shiftInitializationWindow(i + 1);
      // }
      return false;
    }
  }

  if (robust_initialization)
  {
    const Eigen::Vector2d start_xy = pos_window[0].head<2>();
    double max_horizontal_displacement = 0.0;
    int moving_epochs = 0;
    for (int epoch = 0; epoch <= wind_size; ++epoch)
    {
      max_horizontal_displacement = std::max(
          max_horizontal_displacement,
          (pos_window[epoch].head<2>() - start_xy).norm());
      if (vel_window[epoch].head<2>().norm() >=
          init_min_horizontal_speed_mps)
        ++moving_epochs;
    }
    const bool observable =
        max_horizontal_displacement >= init_min_horizontal_displacement_m &&
        moving_epochs >= init_min_moving_epochs;
    ROS_INFO_STREAM_THROTTLE(
        2.0, "[GNSS-INIT] motion gate: displacement_m="
                 << max_horizontal_displacement << '/'
                 << init_min_horizontal_displacement_m
                 << " moving_epochs=" << moving_epochs << '/'
                 << init_min_moving_epochs
                 << " observable=" << (observable ? "yes" : "no"));
    if (!observable)
    {
      shiftInitializationWindow(1);
      return false;
    }
  }

  std::vector<std::vector<ObsPtr>> curr_gnss_meas_buf;
  std::vector<std::vector<EphemBasePtr>> curr_gnss_ephem_buf;
  for (uint32_t i = 0; i <= wind_size; ++i)
  {
    curr_gnss_meas_buf.push_back(gnss_meas_buf[i]);
    curr_gnss_ephem_buf.push_back(gnss_ephem_buf[i]);
  }
  GNSSLIInitializer gnss_li_initializer(
      curr_gnss_meas_buf, curr_gnss_ephem_buf,
      p_assign->latest_gnss_iono_params);
  const double initialization_time =
      time2sec(gnss_meas_buf[wind_size][0]->time);
  // PVT seeding is independent of the selected initialization algorithm and
  // of pvt_is_gt (the latter controls evaluation semantics only).
  if (use_pvt_initial_position)
  {
    const double pvt_age = std::abs(latest_rtk_pvt_time - initialization_time);
    if (!latest_rtk_pvt_valid || !latest_rtk_pvt_ecef.allFinite() ||
        !std::isfinite(pvt_age) || pvt_age > 2.0)
    {
      ROS_WARN_STREAM_THROTTLE(
          2.0, "[GNSS-INIT] waiting for synchronized RTK-PVT: gnss_gpst="
                   << std::fixed << std::setprecision(3) << initialization_time
                   << " latest_pvt_gpst=" << latest_rtk_pvt_time
                   << " max_age_s=2.0");
      shiftInitializationWindow(1);
      return false;
    }
  }
  Eigen::Matrix<double, 7, 1> rough_xyzt;
  rough_xyzt.setZero();
  if (!gnss_li_initializer.coarse_localization(rough_xyzt))
  {
    std::cerr << "Fail to obtain a coarse location.\n";
    shiftInitializationWindow(1);
    return false;
  }
  if (use_pvt_initial_position)
  {
    // Keep the SPP clock-bias estimates, but always replace its position seed
    // with the synchronized receiver PVT when explicitly requested.
    rough_xyzt.head<3>() = latest_rtk_pvt_ecef;
    ROS_INFO_STREAM(
        "[GNSS-INIT] PVT selected as initial ECEF position: gpst="
        << std::fixed << std::setprecision(3) << latest_rtk_pvt_time
        << " ecef_m=[" << latest_rtk_pvt_ecef.transpose() << ']'
        << " robust_initialization="
        << (robust_initialization ? "true" : "false"));
  }
  const int dt_idx = firstValidClockBias(rough_xyzt);
  if (dt_idx < 0)
  {
    std::cerr << "Fail to initialize receiver clock bias.\n";
    shiftInitializationWindow(1);
    return false;
  }
  anc_local.setZero();
  yaw_enu_local = 0.0;
  para_rcv_ddt[0] = 0.0;
  if (robust_initialization)
  {
    std::vector<Eigen::Vector3d> local_positions, local_velocities;
    std::vector<Eigen::Matrix3d> local_attitudes;
    std::vector<Eigen::Vector3d> local_angular_velocities;
    local_positions.reserve(wind_size + 1);
    local_velocities.reserve(wind_size + 1);
    local_attitudes.reserve(wind_size + 1);
    local_angular_velocities.reserve(wind_size + 1);
    for (int epoch = 0; epoch <= wind_size; ++epoch)
    {
      local_positions.push_back(
          pos_window[epoch] - rot_window[epoch] * Tex_imu_r);
      local_velocities.push_back(
          vel_window[epoch] - rot_window[epoch] *
          (omg_window[epoch].cross(Tex_imu_r)));
      local_attitudes.push_back(rot_window[epoch]);
      local_angular_velocities.push_back(omg_window[epoch]);
    }
    GNSSLIInitializer::RobustAlignmentOptions options;
    options.max_iterations = init_max_iterations;
    options.min_valid_spp_epochs = init_min_valid_spp_epochs;
    options.pseudorange_sigma_m = init_pseudorange_sigma_m;
    options.doppler_sigma_mps = init_doppler_sigma_mps;
    options.huber_k = init_huber_k;
    options.anchor_prior_sigma_m = init_anchor_prior_sigma_m;
    options.first_roll_pitch_sigma_deg = init_first_roll_pitch_sigma_deg;
    options.first_yaw_sigma_deg = init_first_yaw_sigma_deg;
    options.lio_position_sigma_m = init_lio_position_sigma_m;
    options.lio_velocity_sigma_mps = init_lio_velocity_sigma_mps;
    options.lio_attitude_sigma_deg = init_lio_attitude_sigma_deg;
    options.max_anchor_std_m = init_max_anchor_std_m;
    options.max_rotation_std_deg = init_max_rotation_std_deg;
    options.max_normalized_rms = init_max_normalized_rms;
    options.use_dd_carrier_phase = init_use_dd_carrier_phase;
    options.base_epoch_tolerance_s = base_epoch_tolerance;
    options.dd_gap_tolerance_s = rtk_ambiguity_gap_tolerance;
    options.dd_sigma_floor_m = init_dd_sigma_floor_m;
    options.ambiguity_prior_sigma_m = init_dd_ambiguity_prior_sigma_m;
    GNSSLIInitializer::RobustAlignmentResult alignment;
    if (!gnss_li_initializer.factor_graph_alignment(
            local_positions, local_velocities, local_attitudes,
            local_angular_velocities, Tex_imu_r, rough_xyzt,
            &base_station_data_, options,
            alignment))
    {
      ROS_WARN_THROTTLE(
          2.0, "[GNSS-INIT] joint pseudorange/Doppler batch rejected; sliding window");
      shiftInitializationWindow(1);
      return false;
    }
    yaw_enu_local = alignment.yaw_rad;
    para_rcv_ddt[0] = alignment.receiver_clock_drift_mps;
    R_ecef_enu = alignment.rotation_ecef_local;
    anc_ecef = alignment.anchor_ecef;
    Rot_gnss_init = alignment.final_attitude;
    pos_window[wind_size] = alignment.final_position;
    vel_window[wind_size] = alignment.final_velocity;
    for (int system = 0; system < 4; ++system)
      para_rcv_dt[4 * wind_size + system] =
          alignment.receiver_clock_bias_m(system);
    ROS_INFO_STREAM(
        "[GNSS-INIT] robust initialization converged: rpy_deg=["
        << alignment.roll_rad * 180.0 / M_PI << ", "
        << alignment.pitch_rad * 180.0 / M_PI << ", "
        << yaw_enu_local * 180.0 / M_PI << ']'
        << " valid_spp_epochs=" << alignment.valid_spp_epochs
        << " doppler_factors=" << alignment.doppler_factors
        << " dd_carrier_factors=" << alignment.dd_carrier_factors
        << " float_ambiguities=" << alignment.float_ambiguities
        << " clock_drift_mps=" << alignment.receiver_clock_drift_mps
        << " anchor_std_m=" << alignment.anchor_max_std_m
        << " rotation_std_deg=" << alignment.rotation_max_std_deg
        << " normalized_rms=" << alignment.normalized_rms);
  }
  else if (use_pvt_initial_position)
  {
    // The PVT position is the antenna position at the current initialization
    // epoch. Convert it to the graph's local-origin anchor rather than setting
    // E(0) to the antenna itself.
    R_ecef_enu = ecef2rotation(latest_rtk_pvt_ecef);
    anc_ecef = latest_rtk_pvt_ecef -
               R_ecef_enu * pos_window[wind_size];
    ROS_INFO_STREAM(
        "[GNSS-INIT] using RTK-PVT directly for initial position: gpst="
        << std::fixed << std::setprecision(3) << latest_rtk_pvt_time
        << " antenna_ecef_m=[" << latest_rtk_pvt_ecef.transpose() << ']'
        << " local_antenna_m=[" << pos_window[wind_size].transpose() << ']'
        << " anchor_ecef_m=[" << anc_ecef.transpose() << ']');
  }
  else
  {
    Eigen::Vector3d mean_antenna_position = Eigen::Vector3d::Zero();
    for (uint32_t i = 0; i <= wind_size; ++i)
      mean_antenna_position += pos_window[i];
    mean_antenna_position /= static_cast<double>(wind_size + 1);
    anc_ecef = rough_xyzt.head<3>();
    R_ecef_enu = ecef2rotation(anc_ecef);
    anc_ecef -= R_ecef_enu * mean_antenna_position;
  }
  if (!robust_initialization)
    para_rcv_dt[4 * wind_size] = rough_xyzt(3 + dt_idx);
    current_smoother_timestamp_ = initialization_time;
    // Seed graph priors only after a valid anchor/alignment has been found.
    SetInit();
    frame_num = 1; // frame_count;
    last_gnss_time = time2sec(gnss_meas_buf[wind_size][0]->time);
    first_gnss_time = time2sec(gnss_meas_buf[wind_size][0]->time);
    // printf("first gnss time: %f", first_gnss_time);
  // }

  for (uint32_t k_ = 1; k_ < wind_size+1; k_++)
  {
    std::vector<ObsPtr>().swap(gnss_meas_buf[k_]);
    std::vector<EphemBasePtr>().swap(gnss_ephem_buf[k_]);
  }
  runISAM2opt();
  return true;
}

// --------------------------------------------------------------------------
// Satellite-state preparation and per-epoch graph orchestration
// --------------------------------------------------------------------------

void GNSSProcess::updateGNSSStatistics(Eigen::Vector3d &pos) // delete
{
  if (!nolidar)
  {
    Eigen::Vector3d anc_cur;
    Eigen::Matrix3d R_enu_local_;
    // if (frame_num == 1)
    // {
    //   anc_cur = anc_ecef;
    //   R_enu_local_ = R_ecef_enu * Eigen::AngleAxisd(yaw_enu_local, Eigen::Vector3d::UnitZ()) * Rot_gnss_init;
    // }
    // else
    {
      anc_cur = p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0));
      R_enu_local_ = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix();
    }
    Eigen::Vector3d enu_pos = R_enu_local_ * pos; // - anc_local);
    // R_ecef_enu = ecef2rotation(anc_cur);
    // ecef_pos = anc_cur + R_ecef_enu * enu_pos;
    ecef_pos = anc_cur + enu_pos;
  }
  else
  {
    ecef_pos = pos;
  }
}

void GNSSProcess::GnssPsrDoppMeas(const ObsPtr &obs_, const EphemBasePtr &ephem_) 
{
  // Prefer the primary signal, but retain B2-only BeiDou observations found
  // in historical u-blox bags so they can also reach the RTK-DD path.
  freq = rtkNavigationFrequency(obs_, &freq_idx);
  LOG_IF(FATAL, freq < 0) << "No navigation observation found.";

  uint32_t sys = satsys(obs_->sat, NULL);
  double tof = obs_->psr[freq_idx] / LIGHT_SPEED;
  gtime_t sv_tx = time_add(obs_->time, -tof);

  if (sys == SYS_GLO)
  {
      GloEphemPtr glo_ephem = std::dynamic_pointer_cast<GloEphem>(ephem_);
      svdt = geph2svdt(sv_tx, glo_ephem);
      sv_tx = time_add(sv_tx, -svdt);
      sv_pos = geph2pos(sv_tx, glo_ephem, &svdt);
      sv_vel = geph2vel(sv_tx, glo_ephem, &svddt);
      tgd = 0.0;
      pr_uura = 2.0 * (obs_->psr_std[freq_idx]/0.16);
      dp_uura = 2.0 * (obs_->dopp_std[freq_idx]/0.256);
  }
  else
  {
      EphemPtr eph = std::dynamic_pointer_cast<Ephem>(ephem_);
      svdt = eph2svdt(sv_tx, eph); // used in eva
      sv_tx = time_add(sv_tx, -svdt);
      sv_pos = eph2pos(sv_tx, eph, &svdt); // used in eva
      sv_vel = eph2vel(sv_tx, eph, &svddt); // used in eva
      tgd = (sys == SYS_BDS && rtkFrequencyNear(freq, FREQ2_BDS))
          ? eph->tgd[1] : eph->tgd[0];
      if (sys == SYS_GAL)
      {
          pr_uura = (eph->ura - 2.0) * (obs_->psr_std[freq_idx]/0.16);
          dp_uura = (eph->ura - 2.0) * (obs_->dopp_std[freq_idx]/0.256);
      }
      else
      {
          pr_uura = (eph->ura - 1.0) * (obs_->psr_std[freq_idx]/0.16);
          dp_uura = (eph->ura - 1.0) * (obs_->dopp_std[freq_idx]/0.256);
      }
  }
  LOG_IF(FATAL, pr_uura <= 0) << "pr_uura is " << pr_uura; // get those parameters mainly, both used in eva
  LOG_IF(FATAL, dp_uura <= 0) << "dp_uura is " << dp_uura;
  // relative_sqrt_info = 10;
}

void GNSSProcess::SvPosCals(const ObsPtr &obs_, const EphemBasePtr &ephem_) 
{
  // The preferred navigation pseudorange supplies transmit time. The
  // resulting satellite position is shared by all carrier bands at this epoch.
  freq = rtkNavigationFrequency(obs_, &freq_idx);
  LOG_IF(FATAL, freq < 0) << "No navigation observation found.";

  uint32_t sys = satsys(obs_->sat, NULL);
  double tof = obs_->psr[freq_idx] / LIGHT_SPEED;
  gtime_t sv_tx = time_add(obs_->time, -tof);

  if (sys == SYS_GLO)
  {
      GloEphemPtr glo_ephem = std::dynamic_pointer_cast<GloEphem>(ephem_);
      svdt = geph2svdt(sv_tx, glo_ephem);
      sv_tx = time_add(sv_tx, -svdt);
      sv_pos = geph2pos(sv_tx, glo_ephem, &svdt);
      sv_vel = geph2vel(sv_tx, glo_ephem, &svddt);
  }
  else
  {
      EphemPtr eph = std::dynamic_pointer_cast<Ephem>(ephem_);
      svdt = eph2svdt(sv_tx, eph); // used in eva
      sv_tx = time_add(sv_tx, -svdt);
      sv_pos = eph2pos(sv_tx, eph, &svdt); // used in eva
      sv_vel = eph2vel(sv_tx, eph, &svddt); // used in eva
  }
}

bool GNSSProcess::Evaluate(state_output &state)
{
  if (gnss_meas_buf[0].empty()) // ||gnss_meas_buf[0].size() < 4) //  
  {
    // cout << "no valid gnss" << endl;
    return false;
  }

  double time_current = time2sec(gnss_meas_buf[0][0]->time);
  current_smoother_timestamp_ = time_current;
  double delta_t = time_current - last_gnss_time;

  gtsam::Rot3 rel_rot; // = gtsam::Rot3(pre_integration->delta_q);
  gtsam::Point3 rel_pos, pos, ba, bg, acc, omg;
  gtsam::Vector3 rel_vel, vel; 
  Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  if (!nolidar) // && !invalid_lidar)
  {
    // LiDAR-enabled mode treats the external local state as this frame's
    // initial estimate and lets GNSS refine the local/global alignment.
    // Eigen::Matrix3d last_rot = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(R(0)).matrix(); // state_const_.rot; // 
    // // cout << "check time period" << pre_integration->sum_dt << ";" << time_current - last_gnss_time <<  endl;
    // Eigen::Vector3d last_pos = p_assign->isamCurrentEstimate.at<gtsam::Vector6>(A(0)).segment<3>(0); // state_.pos; // 
    // Eigen::Vector3d last_vel = p_assign->isamCurrentEstimate.at<gtsam::Vector6>(A(0)).segment<3>(3); // state_.vel; //
    // Eigen::Vector3d cur_grav = state.rot.transpose() * state.gravity; //  
    rot = state.rot; //.normalized().toRotationMatrix(); last_rot.transpose() *
    // rel_rot = gtsam::Rot3(last_rot.transpose() * state.rot.normalized().toRotationMatrix());
    pos = state.pos; // - anc_local; // last_rot.transpose() * (state.pos - last_pos - last_vel * delta_t - 0.5 * state.gravity * delta_t * delta_t);  - last_pos 
    // (state.pos - last_pos);
    vel = state.vel; // last_rot.transpose() * (state.vel - last_vel - state.gravity * delta_t); // (state.vel - last_vel);  - last_vel
    ba = state.ba;
    bg = state.bg;
    acc = state.acc;
    omg = state.omg;
  }
  else
  {
    // No-LiDAR mode connects ECEF states using the accumulated IMU delta.
    ba = state.ba;
    bg = state.bg;
    rel_rot = gtsam::Rot3(pre_integration->delta_q);
    rel_pos = pre_integration->delta_p;
    rel_vel = pre_integration->delta_v; 
  }
  
  initializeFrameEstimate(state);
  // rot_pos = state.rot; //.normalized().toRotationMatrix();
  if (AddFactor(rel_rot, rel_pos, rel_vel, state.gravity, delta_t, time_current, ba, bg, pos, vel, acc, omg, rot))
  {
    frame_num ++;
    // First update: obtain the float navigation and ambiguity solution.
    runISAM2opt();
    // Optional second update: validated integer priors immediately refine the
    // state returned from this same epoch.
    if (rtk_dd_added_this_epoch_)
      attemptIntegerAmbiguityResolution(time_current);
    else
    {
      // A cumulative factor count must not turn an epoch with no accepted
      // carrier observation into an RTK float/fixed solution.
      rtk_solution_type = "STANDARD";
      ambiguity_fix_status = use_dd_carrier_phase
          ? "NO_CURRENT_DD" : "DD_CARRIER_DISABLED";
    }
    // auto ekfPosNoise = p_assign->isam.marginalCovariance(A(frame_num-1));
    // odo_weight = 60 / (ekfPosNoise(0,0) + ekfPosNoise(1,1) + ekfPosNoise(2,2));
  }
  else
  {
    return false;
  }

  // state.cov.block<3,3>(0, 0) = isam.marginalCovariance(R(frame_num-1));
  // state.cov.block<6,6>(3, 3) = isam.marginalCovariance(F(frame_num-1)).block<6, 6>(0, 0);
  
  updateStateFromEstimate(state);
  last_gnss_time = time_current;
  pruneCarrierPhaseHistoryByTime(time_current);
  return true;
}

void GNSSProcess::initializeFrameEstimate(const state_output &state)
{
  if (!nolidar)
  {
    // Local mode separates position/velocity (A), motion/bias terms (O),
    // gravity (G), and attitude (R) for the corresponding factor types.
    Eigen::Matrix<double, 6, 1> position_velocity;
    position_velocity << state.pos, state.vel;
    Eigen::Matrix<double, 12, 1> motion_bias;
    motion_bias << state.omg, state.acc, state.bg, state.ba;
    p_assign->initialEstimate.insert(A(frame_num), gtsam::Vector6(position_velocity));
    p_assign->initialEstimate.insert(G(frame_num), gtsam::Vector3(state.gravity));
    p_assign->initialEstimate.insert(O(frame_num), gtsam::Vector12(motion_bias));
  }
  else
  {
    // Direct ECEF mode packs position, velocity, ba, and bg in F(k).
    Eigen::Matrix<double, 12, 1> navigation_state;
    navigation_state << state.pos, state.vel, state.ba, state.bg;
    p_assign->initialEstimate.insert(F(frame_num), gtsam::Vector12(navigation_state));
  }
  p_assign->initialEstimate.insert(R(frame_num), gtsam::Rot3(state.rot));
}

void GNSSProcess::updateStateFromEstimate(state_output &state)
{
  if (nolidar)
  {
    // In direct ECEF mode the optimized graph state is the exported state.
    const auto navigation_state =
        p_assign->isamCurrentEstimate.at<gtsam::Vector12>(F(frame_num - 1));
    state.rot = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(R(frame_num - 1)).matrix();
    state.pos = navigation_state.segment<3>(0);
    state.vel = navigation_state.segment<3>(3);
    state.ba = navigation_state.segment<3>(6);
    state.bg = navigation_state.segment<3>(9);
    state.gravity = ecef2rotation(state.pos) * gravity_init;
    return;
  }

  const auto position_velocity =
      p_assign->isamCurrentEstimate.at<gtsam::Vector6>(A(frame_num - 1));
  state_const_.rot = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(R(frame_num - 1)).matrix();
  state_const_.pos = position_velocity.segment<3>(0);
  state_const_.vel = position_velocity.segment<3>(3);
  frontend_measurement_covariance_valid = false;
  try
  {
    const gtsam::Matrix navigation_covariance =
        p_assign->optimizer().marginalCovariance(A(frame_num - 1));
    const gtsam::Matrix attitude_covariance =
        p_assign->optimizer().marginalCovariance(R(frame_num - 1));
    if (navigation_covariance.rows() == 6 && navigation_covariance.cols() == 6 &&
        attitude_covariance.rows() == 3 && attitude_covariance.cols() == 3)
    {
      frontend_measurement_covariance.setZero();
      frontend_measurement_covariance.block<3, 3>(0, 0) =
          navigation_covariance.block<3, 3>(0, 0);
      frontend_measurement_covariance.block<3, 3>(6, 6) =
          navigation_covariance.block<3, 3>(3, 3);
      frontend_measurement_covariance.block<3, 3>(0, 6) =
          navigation_covariance.block<3, 3>(0, 3);
      frontend_measurement_covariance.block<3, 3>(6, 0) =
          navigation_covariance.block<3, 3>(3, 0);
      frontend_measurement_covariance.block<3, 3>(3, 3) = attitude_covariance;
      for (int axis = 0; axis < 3; ++axis)
      {
        frontend_measurement_covariance(axis, axis) = std::max(
            frontend_measurement_covariance(axis, axis),
            frontend_position_variance_floor);
        frontend_measurement_covariance(axis + 3, axis + 3) = std::max(
            frontend_measurement_covariance(axis + 3, axis + 3),
            frontend_attitude_variance_floor);
        frontend_measurement_covariance(axis + 6, axis + 6) = std::max(
            frontend_measurement_covariance(axis + 6, axis + 6),
            frontend_velocity_variance_floor);
      }
      frontend_measurement_covariance_valid = sanitizeFrontendCovariance(
          frontend_measurement_covariance,
          frontend_measurement_variance_ceiling);
    }
  }
  catch (const std::exception &exception)
  {
    ROS_WARN_STREAM_THROTTLE(
        2.0, "[GNSS-FRONTEND] backend covariance unavailable: "
                 << exception.what());
  }
  // Gravity is part of the frontend state as well.  Do not let it bypass the
  // feedback switch while pose/velocity/attitude fusion is disabled.
  if (enable_backend_to_frontend_feedback)
  {
    state.gravity = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix().transpose() *
                    ecef2rotation(p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0))) *
                    gravity_init;
  }
}

void GNSSProcess::normalizeLidarInformation()
{
  if (nolidar)
  {
    return;
  }

  double lidar_weight = 0.0;
  if (p_assign->process_feat_num < 10)
  {
    invalid_lidar = true;
  }
  else
  {
    invalid_lidar = norm_vec_num < 10;
    lidar_weight = 2.0 * static_cast<double>(norm_vec_num) /
                   static_cast<double>(p_assign->process_feat_num);
  }
  norm_vec_num = 0;
  p_assign->process_feat_num = 0;

  if (!sqrt_lidar.allFinite())
  {
    ROS_WARN_THROTTLE(
        2.0, "Invalid frontend square-root information: non-finite or "
             "non-positive diagonal");
    invalid_lidar = true;
    return;
  }

  const double minimum_information =
      std::min({sqrt_lidar(0, 0), sqrt_lidar(1, 1), sqrt_lidar(2, 2)});
  const double maximum_information =
      std::max({sqrt_lidar(0, 0), sqrt_lidar(1, 1), sqrt_lidar(2, 2)});
  if (!std::isfinite(minimum_information) || minimum_information <= 0.0)
  {
    ROS_WARN_THROTTLE(
        2.0, "Skipping lidar information normalization: non-positive "
             "position-information diagonal");
    invalid_lidar = true;
    return;
  }

  const double normalization =
      maximum_information / minimum_information > 3.0
          ? 0.5
          : std::max(lidar_weight, 0.5);
  // The legacy normalization fixes the minimum position square-root
  // information. A uniform covariance scale present before this operation
  // would cancel out, so re-apply it afterwards: Sigma'=s Sigma => W'=W/sqrt(s).
  const double covariance_scale =
      std::max(frontend_covariance_scale, std::numeric_limits<double>::epsilon());
  sqrt_lidar *= normalization /
                (minimum_information * std::sqrt(covariance_scale));
}

void GNSSProcess::predictReceiverClock(double delta_t,
                                       double (&rcv_dt)[4],
                                       double &rcv_ddt) const
{
  // Constant-drift prediction: B_k = B_{k-1} + C_{k-1} * dt.
  rcv_ddt = p_assign->isamCurrentEstimate.at<gtsam::Vector1>(C(frame_num - 1))[0];
  const gtsam::Vector4 previous_bias =
      p_assign->isamCurrentEstimate.at<gtsam::Vector4>(B(frame_num - 1));
  for (int system = 0; system < 4; ++system)
  {
    rcv_dt[system] = previous_bias[system] + rcv_ddt * delta_t;
  }
}

void GNSSProcess::updateRoverSatelliteDirections(
    const std::vector<ObsPtr> &raw_observations,
    const std::vector<ObsPtr> &valid_observations,
    const std::vector<EphemBasePtr> &valid_ephemerides,
    const state_output &state)
{
  raw_satellite_directions_.clear();
  valid_satellite_directions_.clear();

  Eigen::Vector3d anchor_ecef = anc_ecef;
  Eigen::Matrix3d ecef_from_local = R_ecef_enu;
  if (p_assign->isamCurrentEstimate.exists(E(0)) &&
      p_assign->isamCurrentEstimate.exists(P(0)))
  {
    anchor_ecef =
        p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0));
    ecef_from_local =
        p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix();
  }

  const Eigen::Vector3d receiver_local =
      state.pos + state.rot * Tex_imu_r;
  const Eigen::Vector3d receiver_ecef =
      anchor_ecef + ecef_from_local * receiver_local;

  const auto append_direction =
      [&](const ObsPtr &observation, const EphemBasePtr &ephemeris,
          std::set<uint32_t> &seen,
          std::vector<RtkSatelliteDirection> &output)
      {
        if (!observation || !seen.insert(observation->sat).second) return;
        const Eigen::Vector3d satellite_ecef =
            visualizationSatelliteEcef(observation, ephemeris);
        if (satellite_ecef.squaredNorm() <= 0.0) return;
        const Eigen::Vector3d local_direction = rtkLocalLineOfSight(
            satellite_ecef, receiver_ecef, ecef_from_local);
        if (local_direction.squaredNorm() <= 0.0) return;
        output.push_back({observation->sat, local_direction});
      };

  std::set<uint32_t> raw_satellites;
  for (const ObsPtr &observation : raw_observations)
  {
    append_direction(observation,
                     closestVisualizationEphemeris(*p_assign, observation),
                     raw_satellites, raw_satellite_directions_);
  }

  std::set<uint32_t> valid_satellites;
  const size_t valid_count =
      std::min(valid_observations.size(), valid_ephemerides.size());
  for (size_t index = 0; index < valid_count; ++index)
  {
    append_direction(valid_observations[index], valid_ephemerides[index],
                     valid_satellites, valid_satellite_directions_);
  }
}

void GNSSProcess::updateSatelliteNlosStatus(
    const Eigen::Vector3d &receiver_local)
{
  nlos_blocked_satellites_.clear();
  if (!rtk_satellite_obstruction_detection || !satellite_nlos_test_) return;

  for (const RtkSatelliteDirection &direction : valid_satellite_directions_)
  {
    if (satellite_nlos_test_(receiver_local,
                             direction.local_unit_direction))
      nlos_blocked_satellites_.insert(direction.satellite);
  }

  if (rtk_debug && !nlos_blocked_satellites_.empty())
  {
    std::ostringstream blocked;
    bool first = true;
    for (const uint32_t satellite : nlos_blocked_satellites_)
    {
      if (!first) blocked << ',';
      first = false;
      blocked << sat2str(satellite);
    }
    ROS_INFO_STREAM_THROTTLE(
        1.0, "[RTK-NLOS] blocked satellites=" << blocked.str()
             << "; excluded from DD reference/subject selection");
  }
}

// --------------------------------------------------------------------------
// Synchronized base/rover multi-frequency double-difference carrier processing
// --------------------------------------------------------------------------

void GNSSProcess::addDoubleDifferenceFactors(
    const std::vector<ObsPtr> &observations,
    const std::vector<EphemBasePtr> &ephemerides,
    const Eigen::Matrix3d &rover_rotation,
    double timestamp,
    std::vector<size_t> &factor_ids)
{
  rtk_dd_added_this_epoch_ = false;
  rtk_carrier_candidates_epoch = 0;
  rtk_carrier_accepted_epoch = 0;
  rtk_carrier_prefit_rejected_epoch = 0;
  rtk_carrier_health_rejected_epoch = 0;
  rtk_carrier_delayed_epoch = 0;
  rtk_mean_satellite_health_epoch = 1.0;
  // Missing or unsynchronized base data disable only this optional RTK path;
  // pseudorange, Doppler, motion, and rover-only carrier factors still run.
  if ((!use_dd_pseudorange && !use_dd_carrier_phase) ||
      base_station_data_.empty()) return;
  double matched_base_timestamp = 0.0;
  const auto *base_epoch = base_station_data_.epoch(
      timestamp, base_epoch_tolerance, &matched_base_timestamp);
  if (!base_epoch)
  {
    ++rtk_base_epoch_misses;
    if (rtk_debug && isRtkDiagnosticEpoch(rtk_base_epoch_misses,
                                          rtk_debug_epoch_interval))
    {
      const double nearest_delta = matched_base_timestamp > 0.0
          ? matched_base_timestamp - timestamp
          : std::numeric_limits<double>::quiet_NaN();
      const bool outside_coverage =
          timestamp < base_station_data_.firstTimestamp() ||
          timestamp > base_station_data_.lastTimestamp();
      // std::ostringstream diagnostic;
      // diagnostic << "[RTK-TIME] no synchronized base epoch rover_gpst="
      //            << std::fixed << std::setprecision(3) << timestamp
      //            << " nearest_base_gpst=" << matched_base_timestamp
      //            << " delta_base_minus_rover_s=" << nearest_delta
      //            << " tolerance_s=" << base_epoch_tolerance
      //            << " outside_coverage=" << (outside_coverage ? "yes" : "no")
      //            << " cumulative_misses=" << rtk_base_epoch_misses
      //            << "; DD/LAMBDA skipped for this rover epoch";
      // With a 10 Hz rover and 1 Hz RINEX, most rover epochs are expected not
      // to match. Reserve WARN for a gap large enough to break an ambiguity
      // arc or for a true coverage problem.
      // if (!std::isfinite(nearest_delta) ||
      //     std::abs(nearest_delta) > rtk_ambiguity_gap_tolerance)
      //   ROS_WARN_STREAM(diagnostic.str());
      // else
      //   ROS_INFO_STREAM(diagnostic.str());
    }
    return;
  }
  ++rtk_synchronized_epochs;

  struct Candidate
  {
    size_t rover_index;
    int frequency_index;
    const BaseCarrierObservation *base;
    Eigen::Vector3d satellite_ecef;
    uint32_t system;
    RtkSignalBand signal_band;
    double wavelength;
    double single_difference_variance_m2;
    double single_difference_phase_m;
    double frequency_hz;
    bool rover_lock_lost;
    bool base_lock_lost;
  };

  struct PseudorangeCandidate
  {
    size_t rover_index;
    const BaseCarrierObservation *base;
    Eigen::Vector3d satellite_ecef;
    uint32_t system;
    double rover_pseudorange_m;
    double variance_m2;
  };

  std::vector<Candidate> candidates;
  std::vector<PseudorangeCandidate> pseudorange_candidates;
  size_t unsupported_signals = 0;
  size_t nlos_satellite_rejections = 0;
  size_t invalid_carriers = 0;
  size_t missing_base_carriers = 0;
  size_t half_cycle_rejections = 0;
  size_t rover_primary = 0, rover_secondary = 0, rover_l5 = 0;
  size_t matched_primary = 0, matched_secondary = 0, matched_l5 = 0;
  size_t rover_extra = 0, rover_wide = 0;
  size_t matched_extra = 0, matched_wide = 0;
  std::vector<std::string> unsupported_examples;
  std::vector<std::string> invalid_phase_examples;
  std::vector<std::string> no_base_examples;
  std::vector<std::string> half_cycle_examples;
  std::set<uint32_t> cycle_slip_satellites;

  // Detect slips before creating any code/carrier DD candidate. Both tests use
  // the rover-minus-base single difference, so a discontinuity at either
  // receiver rejects the complete satellite for this epoch.
  struct DualFrequencyMeasurement
  {
    bool primary_valid = false;
    bool secondary_valid = false;
    double primary_frequency = 0.0;
    double secondary_frequency = 0.0;
    double primary_phase = 0.0;
    double secondary_phase = 0.0;
    double primary_code = 0.0;
    double secondary_code = 0.0;
    const BaseCarrierObservation *primary_base = nullptr;
    const BaseCarrierObservation *secondary_base = nullptr;
  };
  for (const ObsPtr &observation : observations)
  {
    if (!observation) continue;
    DualFrequencyMeasurement dual;
    bool lli_slip = false;
    for (size_t frequency_index = 0;
         frequency_index < observation->freqs.size(); ++frequency_index)
    {
      const double frequency = observation->freqs[frequency_index];
      const double normalized_frequency =
          normalizeRtkFrequency(observation->sat, frequency);
      const RtkSignalBand band =
          classifyRtkSignal(observation, frequency, use_l5, use_secondary);
      if (band != RtkSignalBand::Primary &&
          band != RtkSignalBand::Secondary)
        continue;
      if (frequency_index >= observation->cp.size() ||
          observation->cp[frequency_index] == 0.0)
        continue;
      const BaseCarrierObservation *base = findMatchingBaseCarrier(
          *base_epoch, observation->sat, normalized_frequency);
      if (!base || !std::isfinite(base->carrier_cycles))
        continue;
      const uint8_t rover_lli = frequency_index < observation->LLI.size()
          ? observation->LLI[frequency_index] : 0U;
      lli_slip = lli_slip || rtkCycleSlip(rover_lli) ||
                 rtkCycleSlip(base->loss_of_lock);
      const bool primary = band == RtkSignalBand::Primary;
      bool &valid = primary ? dual.primary_valid : dual.secondary_valid;
      double &stored_frequency = primary ? dual.primary_frequency
                                         : dual.secondary_frequency;
      double &phase = primary ? dual.primary_phase : dual.secondary_phase;
      double &code = primary ? dual.primary_code : dual.secondary_code;
      const BaseCarrierObservation *&stored_base =
          primary ? dual.primary_base : dual.secondary_base;
      valid = true;
      stored_frequency = normalized_frequency;
      phase = observation->cp[frequency_index];
      code = frequency_index < observation->psr.size() &&
                     std::isfinite(observation->psr[frequency_index]) &&
                     observation->psr[frequency_index] > 0.0
          ? observation->psr[frequency_index]
          : std::numeric_limits<double>::quiet_NaN();
      stored_base = base;
    }

    if (lli_slip) cycle_slip_satellites.insert(observation->sat);
    if (!dual.primary_valid || !dual.secondary_valid) continue;

    const double rover_gf = rtkGeometryFreeMeters(
        dual.primary_phase, dual.primary_frequency,
        dual.secondary_phase, dual.secondary_frequency);
    const double base_gf = rtkGeometryFreeMeters(
        dual.primary_base->carrier_cycles, dual.primary_base->frequency_hz,
        dual.secondary_base->carrier_cycles, dual.secondary_base->frequency_hz);
    const double gf_sd = rover_gf - base_gf;
    const bool mw_inputs_valid = std::isfinite(dual.primary_code) &&
        std::isfinite(dual.secondary_code) &&
        std::isfinite(dual.primary_base->pseudorange_m) &&
        dual.primary_base->pseudorange_m > 0.0 &&
        std::isfinite(dual.secondary_base->pseudorange_m) &&
        dual.secondary_base->pseudorange_m > 0.0;
    const double rover_mw = mw_inputs_valid ? rtkMelbourneWubbenaCycles(
        dual.primary_phase, dual.primary_code, dual.primary_frequency,
        dual.secondary_phase, dual.secondary_code, dual.secondary_frequency)
        : std::numeric_limits<double>::quiet_NaN();
    const double base_mw = mw_inputs_valid ? rtkMelbourneWubbenaCycles(
        dual.primary_base->carrier_cycles, dual.primary_base->pseudorange_m,
        dual.primary_base->frequency_hz,
        dual.secondary_base->carrier_cycles,
        dual.secondary_base->pseudorange_m,
        dual.secondary_base->frequency_hz)
        : std::numeric_limits<double>::quiet_NaN();
    const double mw_sd = rover_mw - base_mw;

    auto previous = cycle_slip_states_.find(observation->sat);
    const bool continuous = previous != cycle_slip_states_.end() &&
        rtkArcIsContinuous(previous->second.timestamp, timestamp,
                           rtk_ambiguity_gap_tolerance);
    bool gf_slip = false;
    bool mw_slip = false;
    double gf_jump = 0.0;
    double mw_jump = 0.0;
    if (continuous)
    {
      gf_jump = gf_sd - previous->second.geometry_free_sd_m;
      mw_jump = mw_sd - previous->second.melbourne_wubbena_sd_cycles;
      gf_slip = enable_geometry_free_slip && std::isfinite(gf_sd) &&
          std::abs(gf_jump) > rtk_geometry_free_slip_threshold;
      mw_slip = enable_melbourne_wubbena_slip && std::isfinite(mw_sd) &&
          std::abs(mw_jump) > rtk_melbourne_wubbena_slip_threshold;
    }
    const bool detected_slip = lli_slip || gf_slip || mw_slip;
    const double arc_start_timestamp = continuous && !detected_slip
        ? previous->second.arc_start_timestamp : timestamp;
    cycle_slip_states_[observation->sat] = {
        timestamp, arc_start_timestamp, gf_sd, mw_sd};
    if (gf_slip || mw_slip)
    {
      cycle_slip_satellites.insert(observation->sat);
      ROS_WARN_STREAM("[RTK-SLIP] rejected " << sat2str(observation->sat)
                      << " before DD factors: gf_jump_m="
                      << gf_jump
                      << " mw_jump_cycles="
                      << mw_jump
                      << " gf=" << (gf_slip ? "slip" : "pass")
                      << " mw=" << (mw_slip ? "slip" : "pass"));
    }
  }

  for (size_t index = 0; index < observations.size(); ++index)
  {
    const ObsPtr &observation = observations[index];
    // Gate the complete satellite before frequency classification. A blocked
    // LOS can therefore become neither a reference nor a subject DD carrier.
    if (observation &&
        nlos_blocked_satellites_.count(observation->sat) > 0)
    {
      ++nlos_satellite_rejections;
      continue;
    }
    if (observation && cycle_slip_satellites.count(observation->sat) > 0)
      continue;
    SvPosCals(observations[index], ephemerides[index]);
    for (size_t frequency_index = 0;
         frequency_index < observation->freqs.size(); ++frequency_index)
    {
      // Classify every rover carrier rather than calling L1_freq() once. This
      // preserves separate primary, secondary, and L5 observations.
      const double frequency = observation->freqs[frequency_index];
      const double normalized_frequency =
          normalizeRtkFrequency(observation->sat, frequency);
      const RtkSignalBand signal_band =
          classifyRtkSignal(observation, frequency, use_l5, use_secondary);
      if (signal_band == RtkSignalBand::Unsupported || frequency <= 0.0)
      {
        ++unsupported_signals;
        if (unsupported_examples.size() < 8)
        {
          const uint32_t system = satsys(observation->sat, nullptr);
          std::ostringstream sample;
          sample << sat2str(observation->sat)
                 << '/' << rtkSystemName(system)
                 << "/freqMHz=" << std::fixed << std::setprecision(3)
                 << frequency / 1.0e6;
          if (frequency <= 0.0) sample << "/invalid_freq";
          unsupported_examples.push_back(sample.str());
        }
        continue;
      }
      if (signal_band == RtkSignalBand::Primary) ++rover_primary;
      else if (signal_band == RtkSignalBand::Secondary) ++rover_secondary;
      else if (signal_band == RtkSignalBand::L5) ++rover_l5;
      else if (signal_band == RtkSignalBand::Extra) ++rover_extra;
      else if (signal_band == RtkSignalBand::Wide) ++rover_wide;
      const BaseCarrierObservation *base = findMatchingBaseCarrier(
          *base_epoch, observation->sat, normalized_frequency);
      if (use_dd_pseudorange && signal_band == RtkSignalBand::Primary && base &&
          frequency_index < observation->psr.size() &&
          frequency_index < observation->psr_std.size() &&
          std::isfinite(observation->psr[frequency_index]) &&
          observation->psr[frequency_index] > 0.0 &&
          std::isfinite(base->pseudorange_m) && base->pseudorange_m > 0.0)
      {
        const double rover_sigma = std::max(
            static_cast<double>(observation->psr_std[frequency_index]), 0.1);
        pseudorange_candidates.push_back(
            {index, base, sv_pos, satsys(observation->sat, nullptr),
             observation->psr[frequency_index], rover_sigma * rover_sigma});
      }
      // Code DD operation does not require valid carrier phase. Keeping this
      // gate after pseudorange collection makes the two YAML switches truly
      // independent and avoids creating ambiguity arcs when carrier DD is off.
      if (!use_dd_carrier_phase) continue;
      if (frequency_index >= observation->cp.size() ||
          frequency_index >= observation->cp_std.size() ||
          observation->cp[frequency_index] == 0.0)
      {
        ++invalid_carriers;
        if (invalid_phase_examples.size() < 8)
        {
          std::ostringstream sample;
          sample << sat2str(observation->sat) << '/' << rtkBandName(signal_band)
                 << "/freqMHz=" << std::fixed << std::setprecision(3)
                 << frequency / 1.0e6;
          if (frequency_index >= observation->cp.size())
            sample << "/missing_cp";
          else if (frequency_index >= observation->cp_std.size())
            sample << "/missing_cp_std";
          else
            sample << "/cp_zero";
          invalid_phase_examples.push_back(sample.str());
        }
        continue;
      }
      if (!base)
      {
        ++missing_base_carriers;
        if (no_base_examples.size() < 8)
        {
          std::ostringstream sample;
          sample << sat2str(observation->sat) << '/' << rtkBandName(signal_band)
                 << "/freqMHz=" << std::fixed << std::setprecision(3)
                 << frequency / 1.0e6;
          no_base_examples.push_back(sample.str());
        }
        continue;
      }
      const uint8_t rover_lli = frequency_index < observation->LLI.size()
          ? observation->LLI[frequency_index] : 0U;
      if (rtkHalfCycleInvalid(rover_lli) ||
          rtkHalfCycleInvalid(base->loss_of_lock))
      {
        ++half_cycle_rejections;
        if (half_cycle_examples.size() < 8)
        {
          std::ostringstream sample;
          sample << sat2str(observation->sat) << '/' << rtkBandName(signal_band)
                 << "/freqMHz=" << std::fixed << std::setprecision(3)
                 << frequency / 1.0e6
                 << "/rover_lli=" << static_cast<int>(rover_lli)
                 << "/base_lli=" << static_cast<int>(base->loss_of_lock);
          half_cycle_examples.push_back(sample.str());
        }
        continue;
      }
      if (signal_band == RtkSignalBand::Primary) ++matched_primary;
      else if (signal_band == RtkSignalBand::Secondary) ++matched_secondary;
      else if (signal_band == RtkSignalBand::L5) ++matched_l5;
      else if (signal_band == RtkSignalBand::Extra) ++matched_extra;
      else if (signal_band == RtkSignalBand::Wide) ++matched_wide;

      const double wavelength = LIGHT_SPEED / normalized_frequency;
      const double base_wavelength = LIGHT_SPEED / base->frequency_hz;
      const double single_difference_variance_m2 =
          rtkSingleDifferenceVarianceMeters2(
              observation->cp_std[frequency_index], wavelength,
              base->carrier_std_cycles, base_wavelength);
      if (!std::isfinite(single_difference_variance_m2))
      {
        ++invalid_carriers;
        continue;
      }
      candidates.push_back(
          {index, static_cast<int>(frequency_index), base, sv_pos,
           satsys(observation->sat, nullptr), signal_band, wavelength,
           single_difference_variance_m2,
           observation->cp[frequency_index] * wavelength -
               base->carrier_cycles * base_wavelength,
           normalized_frequency, rtkLossOfLock(rover_lli),
           rtkLossOfLock(base->loss_of_lock)});
    }
  }

  // Maintain visualization tracking arcs for every usable carrier candidate,
  // not only dual-frequency satellites that support GF/MW detection.  This
  // keeps the green RTK-candidate classification and its displayed lock time
  // based on the same carrier set.
  for (const uint32_t satellite : cycle_slip_satellites)
  {
    for (auto &entry : carrier_tracking_states_)
    {
      if (entry.first.first != satellite) continue;
      entry.second.last_timestamp = timestamp;
      entry.second.arc_start_timestamp = timestamp;
    }
  }
  std::set<std::pair<uint32_t, uint8_t>> updated_tracking_arcs;
  for (const Candidate &candidate : candidates)
  {
    const uint32_t satellite = observations[candidate.rover_index]->sat;
    const auto tracking_id = std::make_pair(
        satellite, static_cast<uint8_t>(candidate.signal_band));
    if (!updated_tracking_arcs.insert(tracking_id).second) continue;

    auto previous = carrier_tracking_states_.find(tracking_id);
    const bool continuous = previous != carrier_tracking_states_.end() &&
        rtkArcIsContinuous(previous->second.last_timestamp, timestamp,
                           rtk_ambiguity_gap_tolerance);
    const bool lli_slip = candidate.rover_lock_lost ||
                          candidate.base_lock_lost;
    const double arc_start_timestamp = continuous && !lli_slip
        ? previous->second.arc_start_timestamp : timestamp;
    carrier_tracking_states_[tracking_id] = {
        timestamp, arc_start_timestamp};
  }

  Eigen::Vector3d rover_ecef;
  Eigen::Vector3d antenna_offset;
  if (nolidar)
  {
    rover_ecef = p_assign->initialEstimate.at<gtsam::Vector12>(
        F(frame_num)).head<3>() + rover_rotation * Tex_imu_r;
    antenna_offset = Tex_imu_r;
  }
  else
  {
    const Eigen::Vector3d local =
        p_assign->initialEstimate.at<gtsam::Vector6>(A(frame_num)).head<3>() +
        rover_rotation * Tex_imu_r;
    rover_ecef = p_assign->isamCurrentEstimate.at<gtsam::Vector3>(E(0)) +
                 p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix() * local;
    antenna_offset = rover_rotation * Tex_imu_r;

    // Publish one direction per satellite, even when several frequencies from
    // that satellite contribute DD factors.  The local direction preserves
    // azimuth/elevation while avoiding an unusable orbital-scale RViz scene.
    rtk_satellite_directions_.clear();
    const Eigen::Matrix3d ecef_from_local =
        p_assign->isamCurrentEstimate.at<gtsam::Rot3>(P(0)).matrix();
    std::set<uint32_t> visualized_satellites;
    for (const Candidate &candidate : candidates)
    {
      const uint32_t satellite = observations[candidate.rover_index]->sat;
      if (!visualized_satellites.insert(satellite).second) continue;
      const Eigen::Vector3d local_direction = rtkLocalLineOfSight(
          candidate.satellite_ecef, rover_ecef, ecef_from_local);
      if (local_direction.squaredNorm() <= 0.0) continue;
      rtk_satellite_directions_.push_back({satellite, local_direction});
    }
  }

  const size_t pseudorange_factors_before = rtk_dd_pseudorange_factors;
  // Code DDs use only satellites that survived the complete-satellite NLOS
  // gate above. Choose one primary-code reference independently per system.
  if (use_dd_pseudorange && pseudorange_candidates.size() >= 2)
  {
    std::map<uint32_t, size_t> pseudorange_reference;
    for (size_t index = 0; index < pseudorange_candidates.size(); ++index)
    {
      const auto found = pseudorange_reference.find(
          pseudorange_candidates[index].system);
      if (found == pseudorange_reference.end() ||
          pseudorange_candidates[index].variance_m2 <
              pseudorange_candidates[found->second].variance_m2)
        pseudorange_reference[pseudorange_candidates[index].system] = index;
    }
    const auto code_noise = gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::Cauchy::Create(
            3.0 * double_difference_pseudorange_sigma),
        gtsam::noiseModel::Isotropic::Sigma(
            1, double_difference_pseudorange_sigma));
    for (size_t index = 0; index < pseudorange_candidates.size(); ++index)
    {
      const PseudorangeCandidate &satellite = pseudorange_candidates[index];
      const PseudorangeCandidate &reference =
          pseudorange_candidates[pseudorange_reference.at(satellite.system)];
      if (&satellite == &reference) continue;
      const double measured =
          (satellite.rover_pseudorange_m - satellite.base->pseudorange_m) -
          (reference.rover_pseudorange_m - reference.base->pseudorange_m);
      if (nolidar)
      {
        p_assign->gtSAMgraph.add(ligo::DoubleDiffPseudorangeFactorNolidar(
            R(frame_num), F(frame_num), Tex_imu_r,
            base_station_data_.ecefPosition(), satellite.satellite_ecef,
            reference.satellite_ecef, measured, code_noise));
      }
      else
      {
        p_assign->gtSAMgraph.add(ligo::DoubleDiffPseudorangeFactor(
            E(0), P(0), A(frame_num), antenna_offset,
            base_station_data_.ecefPosition(), satellite.satellite_ecef,
            reference.satellite_ecef, measured, code_noise));
      }
      factor_ids.push_back(id_accumulate++);
      ++rtk_dd_pseudorange_factors;
    }
  }

  // Pseudorange DD factors above are complete. Carrier-specific reference
  // selection, ambiguity variables, and factor insertion must remain disabled
  // when requested, even if code DD is active.
  if (!use_dd_carrier_phase) return;

  using ReferenceGroup = std::pair<uint32_t, RtkSignalBand>;
  // A reference is chosen independently per constellation and band. Mixing
  // frequencies in one DD would not leave a single integer-wavelength ambiguity.
  std::map<ReferenceGroup, size_t> reference_by_group;
  // Preserve the previous reference while it is still observed. This avoids
  // creating new DD ambiguity definitions because of small quality changes.
  for (size_t index = 0; index < candidates.size(); ++index)
  {
    const ReferenceGroup group(candidates[index].system,
                               candidates[index].signal_band);
    const auto found = reference_by_group.find(group);
    if (found == reference_by_group.end() ||
        candidates[index].single_difference_variance_m2 <
            candidates[found->second].single_difference_variance_m2)
      reference_by_group[group] = index;
  }
  for (size_t index = 0; index < candidates.size(); ++index)
  {
    const ReferenceGroup group(candidates[index].system,
                               candidates[index].signal_band);
    const auto previous_reference = reference_satellites_.find(
        {group.first, static_cast<uint8_t>(group.second)});
    if (previous_reference != reference_satellites_.end() &&
        previous_reference->second ==
            observations[candidates[index].rover_index]->sat)
      reference_by_group[group] = index;
  }
  // Prefer a common primary/secondary reference within each constellation.
  // This preserves the raw DD measurements while making their integer
  // difference a valid wide-lane ambiguity. The lowest combined variance is
  // used unless the previous common reference is still available.
  struct DualBandCandidate
  {
    size_t primary = std::numeric_limits<size_t>::max();
    size_t secondary = std::numeric_limits<size_t>::max();
  };
  std::map<std::pair<uint32_t, uint32_t>, DualBandCandidate> dual_band;
  for (size_t index = 0; index < candidates.size(); ++index)
  {
    const Candidate &candidate = candidates[index];
    if (candidate.signal_band != RtkSignalBand::Primary &&
        candidate.signal_band != RtkSignalBand::Secondary)
      continue;
    const uint32_t satellite = observations[candidate.rover_index]->sat;
    DualBandCandidate &entry = dual_band[{candidate.system, satellite}];
    if (candidate.signal_band == RtkSignalBand::Primary) entry.primary = index;
    else entry.secondary = index;
  }
  std::map<uint32_t, std::pair<size_t, double>> best_common_reference;
  for (const auto &entry : dual_band)
  {
    if (entry.second.primary == std::numeric_limits<size_t>::max() ||
        entry.second.secondary == std::numeric_limits<size_t>::max())
      continue;
    const double variance =
        candidates[entry.second.primary].single_difference_variance_m2 +
        candidates[entry.second.secondary].single_difference_variance_m2;
    auto found = best_common_reference.find(entry.first.first);
    if (found == best_common_reference.end() || variance < found->second.second)
      best_common_reference[entry.first.first] = {entry.second.primary, variance};
  }
  for (auto &entry : best_common_reference)
  {
    const uint32_t system = entry.first;
    const auto previous_primary = reference_satellites_.find(
        {system, static_cast<uint8_t>(RtkSignalBand::Primary)});
    const auto previous_secondary = reference_satellites_.find(
        {system, static_cast<uint8_t>(RtkSignalBand::Secondary)});
    if (previous_primary != reference_satellites_.end() &&
        previous_secondary != reference_satellites_.end() &&
        previous_primary->second == previous_secondary->second)
    {
      const auto previous = dual_band.find({system, previous_primary->second});
      if (previous != dual_band.end() &&
          previous->second.primary != std::numeric_limits<size_t>::max() &&
          previous->second.secondary != std::numeric_limits<size_t>::max())
        entry.second.first = previous->second.primary;
    }
    const uint32_t satellite =
        observations[candidates[entry.second.first].rover_index]->sat;
    const DualBandCandidate &indices = dual_band.at({system, satellite});
    reference_by_group[{system, RtkSignalBand::Primary}] = indices.primary;
    reference_by_group[{system, RtkSignalBand::Secondary}] = indices.secondary;
  }
  for (const auto &entry : reference_by_group)
  {
    const Candidate &reference = candidates[entry.second];
    reference_satellites_[{entry.first.first,
                           static_cast<uint8_t>(entry.first.second)}] =
        observations[reference.rover_index]->sat;
  }

  const size_t factors_before = rtk_double_difference_factors;
  const size_t secondary_before = rtk_secondary_factors;
  const size_t l5_before = rtk_l5_factors;
  size_t new_arcs = 0;
  size_t reset_arcs = 0;
  double minimum_dd_sigma_m = std::numeric_limits<double>::infinity();
  double maximum_dd_sigma_m = 0.0;
  double sum_dd_sigma_m = 0.0;
  std::vector<std::string> dd_sigma_examples;

  const auto ambiguity_prior_noise =
      gtsam::noiseModel::Isotropic::Sigma(1, ambiguity_prior_sigma);
  double health_sum = 0.0;
  size_t health_samples = 0;
  for (size_t index = 0; index < candidates.size(); ++index)
  {
    const Candidate &satellite = candidates[index];
    const ReferenceGroup group(satellite.system, satellite.signal_band);
    const Candidate &reference = candidates[reference_by_group.at(group)];
    if (&satellite == &reference) continue;
    ++rtk_carrier_candidates_epoch;

    const double measurement_sigma = rtkDoubleDifferenceSigmaMeters(
        satellite.single_difference_variance_m2,
        reference.single_difference_variance_m2,
        double_difference_sigma_floor);
    if (!std::isfinite(measurement_sigma) || measurement_sigma <= 0.0)
      continue;
    const ObsPtr &satellite_obs = observations[satellite.rover_index];
    const ObsPtr &reference_obs = observations[reference.rover_index];
    const double measured = satellite.single_difference_phase_m -
                            reference.single_difference_phase_m;
    // DD geometry cancels receiver/satellite clock terms. The ambiguity state
    // absorbs the remaining integer carrier term (and float atmospheric error).
    const double geometry =
        (satellite.satellite_ecef - rover_ecef).norm() -
        (satellite.satellite_ecef - base_station_data_.ecefPosition()).norm() -
        (reference.satellite_ecef - rover_ecef).norm() +
        (reference.satellite_ecef - base_station_data_.ecefPosition()).norm();

    const AmbiguityId ambiguity_id(
        reference_obs->sat, satellite_obs->sat,
        static_cast<uint8_t>(satellite.signal_band));
    auto ambiguity = ambiguities_.find(ambiguity_id);
    const bool ambiguity_existed = ambiguity != ambiguities_.end();
    const bool satellite_lock_lost = satellite.rover_lock_lost;
    const bool reference_lock_lost = reference.rover_lock_lost;
    const bool satellite_base_lock_lost = satellite.base_lock_lost;
    const bool reference_base_lock_lost = reference.base_lock_lost;
    const double arc_gap = ambiguity_existed
        ? timestamp - ambiguity->second.last_timestamp
        : std::numeric_limits<double>::quiet_NaN();
    const bool discontinuous_gap = ambiguity_existed &&
        !rtkArcIsContinuous(ambiguity->second.last_timestamp, timestamp,
                            rtk_ambiguity_gap_tolerance);
    const bool reset_ambiguity =
        ambiguity == ambiguities_.end() || satellite_lock_lost ||
        reference_lock_lost ||
        satellite_base_lock_lost || reference_base_lock_lost ||
        discontinuous_gap;
    if (reset_ambiguity && ambiguity_existed)
    {
      // Retire the old arc immediately. In particular, delayed admission must
      // never leave a slipped ambiguity available for the next epoch.
      ambiguities_.erase(ambiguity);
      ambiguity = ambiguities_.end();
    }

    // A DD carrier measurement should be nearly constant after subtracting
    // geometry.  Test that observable before creating a graph variable: a bad
    // first sample can otherwise receive its own ambiguity and have zero
    // residual, making conventional post-fit rejection ineffective.
    const double ambiguity_sample = measured - geometry;
    ProvisionalAmbiguityArc &provisional = provisional_ambiguities_[ambiguity_id];
    const bool provisional_continuous =
        provisional.consecutive_epochs > 0 &&
        rtkArcIsContinuous(provisional.last_timestamp, timestamp,
                           rtk_ambiguity_gap_tolerance) &&
        !satellite_lock_lost && !reference_lock_lost &&
        !satellite_base_lock_lost && !reference_base_lock_lost;
    if (!provisional_continuous)
      provisional = ProvisionalAmbiguityArc{};

    // Bootstrap a new arc before gating it. The first samples establish its
    // float ambiguity; otherwise centimetre-level measurement sigma makes the
    // second sample reject almost every arc while global alignment settles.
    const int admission_epochs = std::max(1, rtk_ambiguity_admission_epochs);
    const bool has_prefit_history =
        provisional.consecutive_epochs >= admission_epochs;
    const double prefit_residual = has_prefit_history
        ? ambiguity_sample - provisional.mean_ambiguity_m : 0.0;
    const double prefit_sigma = std::hypot(
        measurement_sigma, std::max(0.0, rtk_prefit_process_sigma_m));
    const bool prefit_failed = rtk_enable_prefit_gate && has_prefit_history &&
        std::abs(prefit_residual) > rtk_prefit_gate_sigma * prefit_sigma;

    SatelliteHealthState &subject_health = satellite_health_[satellite_obs->sat];
    SatelliteHealthState &reference_health = satellite_health_[reference_obs->sat];
    if (subject_health.last_timestamp == 0.0) subject_health.score = 1.0;
    if (reference_health.last_timestamp == 0.0) reference_health.score = 1.0;
    if (rtk_enable_satellite_health)
    {
      if (prefit_failed)
        subject_health.score *= rtk_health_failure_decay;
      else
        subject_health.score += rtk_health_recovery_rate *
                                (1.0 - subject_health.score);
      subject_health.score = std::max(0.0, std::min(1.0, subject_health.score));
    }
    subject_health.last_timestamp = timestamp;
    reference_health.last_timestamp = timestamp;
    const double pair_health = rtk_enable_satellite_health
        ? std::min(subject_health.score, reference_health.score) : 1.0;
    health_sum += pair_health;
    ++health_samples;

    if (prefit_failed)
    {
      ++rtk_carrier_prefit_rejected_epoch;
      continue;
    }
    if (rtk_enable_satellite_health && pair_health < rtk_health_min_score)
    {
      ++rtk_carrier_health_rejected_epoch;
      continue;
    }

    const double health_sigma_scale = rtk_enable_satellite_health
        ? std::min(rtk_health_max_sigma_scale,
                   1.0 / std::sqrt(std::max(pair_health, 1.0e-3)))
        : 1.0;
    const double effective_sigma = measurement_sigma * health_sigma_scale;

    ++provisional.consecutive_epochs;
    const double delta = ambiguity_sample - provisional.mean_ambiguity_m;
    provisional.mean_ambiguity_m += delta / provisional.consecutive_epochs;
    provisional.squared_deviation_sum +=
        delta * (ambiguity_sample - provisional.mean_ambiguity_m);
    provisional.last_timestamp = timestamp;

    // Delayed admission is validation, not measurement decimation. Preserve
    // each accepted DD with its original navigation-state key so the complete
    // beginning of a subsequently admitted arc can be inserted retroactively.
    if (reset_ambiguity && rtk_backfill_delayed_factors)
    {
      provisional.buffered_measurements.push_back(
          {static_cast<size_t>(frame_num), antenna_offset,
           satellite.satellite_ecef, reference.satellite_ecef,
           measured, effective_sigma});
    }

    if (reset_ambiguity && rtk_enable_delayed_ambiguity_admission &&
        provisional.consecutive_epochs <
            admission_epochs)
    {
      ++rtk_carrier_delayed_epoch;
      continue;
    }

    if (reset_ambiguity)
    {
      // A slip, gap, reference change, or band change starts a new ambiguity
      // key so an earlier integer constraint can never contaminate this arc.
      const gtsam::Key key = gtsam::Symbol('n', next_ambiguity_id_++);
      const bool integer_compatible =
          std::abs(satellite.wavelength - reference.wavelength) < 1.0e-8;
      ambiguity = ambiguities_.insert_or_assign(
          ambiguity_id,
          AmbiguityState{key, timestamp,
                         integer_compatible ? satellite.wavelength : 0.0,
                         rtk_backfill_delayed_factors
                             ? provisional.consecutive_epochs : 1,
                         false, 0}).first;
      const double initial_ambiguity = provisional.mean_ambiguity_m;
      p_assign->initialEstimate.insert(key, gtsam::Vector1(initial_ambiguity));
      p_assign->gtSAMgraph.add(gtsam::PriorFactor<gtsam::Vector1>(
          key, gtsam::Vector1(initial_ambiguity), ambiguity_prior_noise));
      factor_ids.push_back(id_accumulate++);
      ++new_arcs;
      if (ambiguity_existed) ++reset_arcs;

      if (rtk_debug)
      {
        ROS_INFO_STREAM(
            "[RTK-DD] new float ambiguity epoch=" << std::fixed
            << std::setprecision(3) << timestamp
            << " key=" << gtsam::DefaultKeyFormatter(key)
            << " band=" << rtkBandName(satellite.signal_band)
            << " ref=" << sat2str(reference_obs->sat)
            << " sat=" << sat2str(satellite_obs->sat)
            << " measured_m=" << measured
            << " geometry_m=" << geometry
            << " dd_sigma_m=" << measurement_sigma
            << " target_sd_sigma_m="
            << std::sqrt(satellite.single_difference_variance_m2)
            << " ref_sd_sigma_m="
            << std::sqrt(reference.single_difference_variance_m2)
            << " sigma_floor_m=" << double_difference_sigma_floor
            << " float_init_m=" << initial_ambiguity
            << " float_init_cycles="
            << (ambiguity->second.wavelength > 0.0
                    ? initial_ambiguity / ambiguity->second.wavelength
                    : std::numeric_limits<double>::quiet_NaN())
            << " reset_reason="
            << (!ambiguity_existed ? "new" :
                satellite_lock_lost ? "rover_sat_lli" :
                reference_lock_lost ? "rover_ref_lli" :
                satellite_base_lock_lost ? "base_sat_lli" :
                reference_base_lock_lost ? "base_ref_lli" :
                discontinuous_gap ? "epoch_gap" : "unknown")
            << " rover_sat_lli="
            << (satellite.frequency_index < static_cast<int>(satellite_obs->LLI.size())
                    ? static_cast<int>(satellite_obs->LLI[satellite.frequency_index]) : -1)
            << " rover_ref_lli="
            << (reference.frequency_index < static_cast<int>(reference_obs->LLI.size())
                    ? static_cast<int>(reference_obs->LLI[reference.frequency_index]) : -1)
            << " base_sat_lli=" << static_cast<int>(satellite.base->loss_of_lock)
            << " base_ref_lli=" << static_cast<int>(reference.base->loss_of_lock)
            << " epoch_gap_s=" << arc_gap);
      }
    }
    else
    {
      // Consecutive epochs are later used as a lock-duration fixing gate.
      ++ambiguity->second.consecutive_epochs;
    }
    ambiguity->second.last_timestamp = timestamp;
    ambiguity->second.latest_measured = measured;
    ambiguity->second.latest_geometry = geometry;

    const auto state_is_available = [&](size_t historical_frame) {
      const gtsam::Key key = nolidar
          ? F(historical_frame) : A(historical_frame);
      return p_assign->initialEstimate.exists(key) ||
             p_assign->isamCurrentEstimate.exists(key);
    };
    const auto add_measurement_factor = [&]
        (const ProvisionalAmbiguityArc::BufferedMeasurement &measurement) {
      if (!state_is_available(measurement.frame_index))
      {
        ROS_WARN_STREAM_THROTTLE(
            1.0, "[RTK-DD] cannot backfill admitted carrier factor at frame="
                     << measurement.frame_index
                     << "; navigation state has left the fixed-lag window");
        return;
      }
      const auto measurement_noise = gtsam::noiseModel::Isotropic::Sigma(
          1, measurement.effective_sigma_m);
      if (nolidar)
      {
        p_assign->gtSAMgraph.add(ligo::DoubleDiffCarrierFactorNolidar(
            R(measurement.frame_index), F(measurement.frame_index),
            ambiguity->second.key, Tex_imu_r,
            base_station_data_.ecefPosition(), measurement.satellite_ecef,
            measurement.reference_ecef, measurement.measured_m,
            measurement_noise));
      }
      else
      {
        p_assign->gtSAMgraph.add(ligo::DoubleDiffCarrierFactor(
            E(0), P(0), A(measurement.frame_index), ambiguity->second.key,
            measurement.antenna_offset, base_station_data_.ecefPosition(),
            measurement.satellite_ecef, measurement.reference_ecef,
            measurement.measured_m, measurement_noise));
      }
      factor_ids.push_back(id_accumulate++);
      ++ambiguity->second.dd_observation_count;
      ++rtk_double_difference_factors;
      ++rtk_carrier_accepted_epoch;
    };

    if (reset_ambiguity && rtk_backfill_delayed_factors)
    {
      for (const auto &buffered : provisional.buffered_measurements)
        add_measurement_factor(buffered);
      provisional.buffered_measurements.clear();
    }
    else
    {
      add_measurement_factor(
          {static_cast<size_t>(frame_num), antenna_offset,
           satellite.satellite_ecef, reference.satellite_ecef,
           measured, effective_sigma});
    }
    minimum_dd_sigma_m = std::min(minimum_dd_sigma_m, measurement_sigma);
    maximum_dd_sigma_m = std::max(maximum_dd_sigma_m, measurement_sigma);
    sum_dd_sigma_m += measurement_sigma;
    if (dd_sigma_examples.size() < 8)
    {
      std::ostringstream sample;
      sample << sat2str(reference_obs->sat) << "->"
             << sat2str(satellite_obs->sat) << '/'
             << rtkBandName(satellite.signal_band)
             << "/sigma_m=" << std::fixed << std::setprecision(6)
             << measurement_sigma
             << "/target_sd_sigma_m="
             << std::sqrt(satellite.single_difference_variance_m2)
             << "/ref_sd_sigma_m="
             << std::sqrt(reference.single_difference_variance_m2)
             << "/floor_m=" << double_difference_sigma_floor;
      dd_sigma_examples.push_back(sample.str());
    }
    if (satellite.signal_band == RtkSignalBand::Secondary)
      ++rtk_secondary_factors;
    if (satellite.signal_band == RtkSignalBand::L5) ++rtk_l5_factors;
  }
  if (health_samples > 0)
    rtk_mean_satellite_health_epoch = health_sum / health_samples;
  const size_t epoch_factors = rtk_double_difference_factors - factors_before;
  rtk_dd_added_this_epoch_ = epoch_factors > 0;
  if (epoch_factors == 0) ++rtk_zero_factor_epochs;
  if (rtk_debug &&
      (epoch_factors == 0 || isRtkDiagnosticEpoch(
                                 rtk_synchronized_epochs,
                                 rtk_debug_epoch_interval)))
  {
    std::ostringstream references;
    bool first = true;
    for (const auto &entry : reference_by_group)
    {
      if (!first) references << ',';
      first = false;
      references << sat2str(candidates[entry.second].base->satellite)
                 << '/' << rtkBandName(entry.first.second);
    }
    std::ostringstream unsupported_detail;
    for (size_t index = 0; index < unsupported_examples.size(); ++index)
    {
      if (index > 0) unsupported_detail << ',';
      unsupported_detail << unsupported_examples[index];
    }
    std::ostringstream invalid_phase_detail;
    for (size_t index = 0; index < invalid_phase_examples.size(); ++index)
    {
      if (index > 0) invalid_phase_detail << ',';
      invalid_phase_detail << invalid_phase_examples[index];
    }
    std::ostringstream no_base_detail;
    for (size_t index = 0; index < no_base_examples.size(); ++index)
    {
      if (index > 0) no_base_detail << ',';
      no_base_detail << no_base_examples[index];
    }
    std::ostringstream half_cycle_detail;
    for (size_t index = 0; index < half_cycle_examples.size(); ++index)
    {
      if (index > 0) half_cycle_detail << ',';
      half_cycle_detail << half_cycle_examples[index];
    }
    std::ostringstream dd_sigma_detail;
    for (size_t index = 0; index < dd_sigma_examples.size(); ++index)
    {
      if (index > 0) dd_sigma_detail << ',';
      dd_sigma_detail << dd_sigma_examples[index];
    }
    ROS_INFO_STREAM(
        "[RTK-DD] epoch=" << std::fixed << std::setprecision(3) << timestamp
        << " base_epoch=" << matched_base_timestamp
        << " base_minus_rover_ms="
        << (matched_base_timestamp - timestamp) * 1000.0
        << " synchronized_epoch=" << rtk_synchronized_epochs
        << " candidates=" << candidates.size()
        << " rover_signals=[primary:" << rover_primary
        << ",secondary:" << rover_secondary << ",l5:" << rover_l5
        << ",extra:" << rover_extra << ",wide:" << rover_wide << ']'
        << " matched_signals=[primary:" << matched_primary
        << ",secondary:" << matched_secondary << ",l5:" << matched_l5
        << ",extra:" << matched_extra << ",wide:" << matched_wide << ']'
        << " rejected=[unsupported:" << unsupported_signals
        << ",nlos_satellites:" << nlos_satellite_rejections
        << ",invalid_phase:" << invalid_carriers
        << ",no_base_signal:" << missing_base_carriers
        << ",half_cycle:" << half_cycle_rejections << ']'
        << " unsupported_examples=[" << unsupported_detail.str() << ']'
        << " invalid_phase_examples=[" << invalid_phase_detail.str() << ']'
        << " no_base_examples=[" << no_base_detail.str() << ']'
        << " half_cycle_examples=[" << half_cycle_detail.str() << ']'
        << " groups=" << reference_by_group.size()
        << " references=[" << references.str() << ']'
        << " factors_added=" << epoch_factors
        << " carrier_quality=[accepted:" << rtk_carrier_accepted_epoch
        << ",prefit_rejected:" << rtk_carrier_prefit_rejected_epoch
        << ",health_rejected:" << rtk_carrier_health_rejected_epoch
        << ",delayed:" << rtk_carrier_delayed_epoch
        << ",mean_health:" << rtk_mean_satellite_health_epoch << ']'
        << " dd_pseudorange_added="
        << (rtk_dd_pseudorange_factors - pseudorange_factors_before)
        << " dd_sigma_m=[min:"
        << (epoch_factors > 0 ? minimum_dd_sigma_m : 0.0)
        << ",mean:"
        << (epoch_factors > 0 ? sum_dd_sigma_m / epoch_factors : 0.0)
        << ",max:"
        << (epoch_factors > 0 ? maximum_dd_sigma_m : 0.0)
        << ",floor:" << double_difference_sigma_floor << ']'
        << " dd_sigma_examples=[" << dd_sigma_detail.str() << ']'
        << " secondary_added="
        << (rtk_secondary_factors - secondary_before)
        << " l5_added=" << (rtk_l5_factors - l5_before)
        << " new_arcs=" << new_arcs
        << " reset_arcs=" << reset_arcs
        << " active_arcs=" << ambiguities_.size()
        << " zero_factor_epochs=" << rtk_zero_factor_epochs
        << " total_DD=" << rtk_double_difference_factors);
  }
}

// --------------------------------------------------------------------------
// Float-to-fixed ambiguity resolution
// --------------------------------------------------------------------------

bool GNSSProcess::attemptIntegerAmbiguityResolution(double timestamp)
{
  // These diagnostics describe the current attempt, never a stale earlier fix.
  last_lambda_ratio = 0.0;
  last_lambda_gaussian_success_lower_bound = 0.0;
  last_lambda_cn_success_lower_bound = 0.0;
  if (!use_dd_carrier_phase || ambiguities_.empty())
  {
    integer_solution_available = false;
    rtk_float_ambiguity_count = 0;
    rtk_fixed_ambiguity_count = 0;
    ambiguity_fix_status = !use_dd_carrier_phase
        ? "DD_CARRIER_DISABLED" : "NO_AMBIGUITIES";
    updateRtkSolutionType();
    return false;
  }

  integer_solution_available = false;
  struct EligibleAmbiguity
  {
    AmbiguityId id;
    AmbiguityState *state;
  };
  std::vector<EligibleAmbiguity> eligible;
  size_t active_float = 0;
  size_t active_fixed = 0;
  size_t waiting_for_lock = 0;
  for (auto &entry : ambiguities_)
  {
    AmbiguityState &ambiguity = entry.second;
    const bool active = rtkArcIsContinuous(
        ambiguity.last_timestamp, timestamp, rtk_ambiguity_gap_tolerance);
    if (!active) continue;
    if (ambiguity.fixed)
    {
      ++active_fixed;
      integer_solution_available = true;
      continue;
    }
    ++active_float;
    if (ambiguity.consecutive_epochs < lambda_min_lock_epochs)
      ++waiting_for_lock;
    if (ambiguity.wavelength > 0.0 &&
        ambiguity.consecutive_epochs >= lambda_min_lock_epochs &&
        p_assign->isamCurrentEstimate.exists(ambiguity.key))
      eligible.push_back({entry.first, &ambiguity});
  }
  rtk_float_ambiguity_count = active_float;
  rtk_fixed_ambiguity_count = active_fixed;

  if (!enable_integer_fixing)
  {
    ambiguity_fix_status = "INTEGER_FIXING_DISABLED";
    updateRtkSolutionType();
    return false;
  }

  // Stage 1: resolve N_primary-N_secondary from the joint covariance of the
  // raw ambiguity states. No lane observation is added, so the carrier data
  // enter the graph exactly once. Only pairs with identical DD reference and
  // subject satellites have a valid integer difference.
  struct LanePair
  {
    EligibleAmbiguity *primary = nullptr;
    EligibleAmbiguity *secondary = nullptr;
  };
  using SatellitePair = std::pair<uint32_t, uint32_t>;
  std::map<SatellitePair, LanePair> lane_pairs_by_satellite;
  for (EligibleAmbiguity &ambiguity : eligible)
  {
    const RtkSignalBand band =
        static_cast<RtkSignalBand>(std::get<2>(ambiguity.id));
    LanePair &pair = lane_pairs_by_satellite[
        {std::get<0>(ambiguity.id), std::get<1>(ambiguity.id)}];
    if (band == RtkSignalBand::Primary) pair.primary = &ambiguity;
    if (band == RtkSignalBand::Secondary) pair.secondary = &ambiguity;
  }
  std::vector<LanePair> lane_pairs;
  for (const auto &entry : lane_pairs_by_satellite)
  {
    const LanePair &pair = entry.second;
    if (!pair.primary || !pair.secondary) continue;
    const auto keys = std::make_pair(pair.primary->state->key,
                                     pair.secondary->state->key);
    if (fixed_wide_lanes_.count(keys) == 0) lane_pairs.push_back(pair);
  }

  Eigen::VectorXd cached_lane_float;
  Eigen::MatrixXd cached_lane_covariance;
  std::vector<size_t> lane_covariance_indices(lane_pairs.size());
  std::iota(lane_covariance_indices.begin(), lane_covariance_indices.end(), 0);

  while (lane_pairs.size() >= 2)
  {
    try
    {
      // jointMarginalCovariance is the expensive operation. Compute the full
      // lane covariance once; removing a weak lane only requires selecting a
      // principal submatrix of that same marginal covariance.
      if (cached_lane_float.size() == 0)
      {
        gtsam::KeyVector raw_keys;
        std::vector<std::pair<size_t, size_t>> transform_indices;
        raw_keys.reserve(2 * lane_pairs.size());
        transform_indices.reserve(lane_pairs.size());
        for (const LanePair &pair : lane_pairs)
        {
          const size_t primary_index = raw_keys.size();
          raw_keys.push_back(pair.primary->state->key);
          const size_t secondary_index = raw_keys.size();
          raw_keys.push_back(pair.secondary->state->key);
          transform_indices.push_back({primary_index, secondary_index});
        }
        const gtsam::JointMarginal joint =
          p_assign->optimizer().jointMarginalCovariance(raw_keys);
        Eigen::VectorXd raw_float(raw_keys.size());
        Eigen::MatrixXd raw_covariance(raw_keys.size(), raw_keys.size());
        for (size_t row = 0; row < raw_keys.size(); ++row)
        {
          const LanePair &row_pair = lane_pairs[row / 2];
          const AmbiguityState *row_state = row % 2 == 0
              ? row_pair.primary->state : row_pair.secondary->state;
          raw_float[row] =
              p_assign->isamCurrentEstimate.at<gtsam::Vector1>(raw_keys[row])[0] /
              row_state->wavelength;
          for (size_t column = 0; column < raw_keys.size(); ++column)
          {
            const LanePair &column_pair = lane_pairs[column / 2];
            const AmbiguityState *column_state = column % 2 == 0
                ? column_pair.primary->state : column_pair.secondary->state;
            raw_covariance(row, column) =
                joint.at(raw_keys[row], raw_keys[column])(0, 0) /
                (row_state->wavelength * column_state->wavelength);
          }
        }
        const Eigen::MatrixXd transform =
            ligo::wideLaneTransform(raw_keys.size(), transform_indices);
        cached_lane_float = transform * raw_float;
        cached_lane_covariance =
            transform * raw_covariance * transform.transpose();
      }

      Eigen::VectorXd lane_float(lane_pairs.size());
      Eigen::MatrixXd lane_covariance(lane_pairs.size(), lane_pairs.size());
      for (size_t row = 0; row < lane_pairs.size(); ++row)
      {
        lane_float[row] = cached_lane_float[lane_covariance_indices[row]];
        for (size_t column = 0; column < lane_pairs.size(); ++column)
          lane_covariance(row, column) = cached_lane_covariance(
              lane_covariance_indices[row], lane_covariance_indices[column]);
      }

      size_t worst_index = 0;
      double worst_std = -1.0;
      for (size_t index = 0; index < lane_pairs.size(); ++index)
      {
        const double standard_deviation = lane_covariance(index, index) > 0.0
            ? std::sqrt(lane_covariance(index, index))
            : std::numeric_limits<double>::infinity();
        if (standard_deviation > worst_std)
        {
          worst_std = standard_deviation;
          worst_index = index;
        }
      }
      if (!lane_covariance.allFinite() || worst_std > lambda_max_std_cycles)
      {
        lane_pairs.erase(lane_pairs.begin() + worst_index);
        lane_covariance_indices.erase(
            lane_covariance_indices.begin() + worst_index);
        continue;
      }
      const LambdaResult lane_result =
          LambdaAmbiguityResolver::solve(lane_float, lane_covariance, 2);
      const double lane_ratio = lane_result.valid &&
              lane_result.squared_norms.size() >= 2
          ? lane_result.squared_norms[1] /
                std::max(lane_result.squared_norms[0], 1.0e-12)
          : 0.0;
      // Preserve hierarchical ambiguity resolution: a validated wide-lane
      // constraint improves the conditional covariance used by the final raw
      // ambiguity solve.  The CN success-bound gate belongs to that final ILS
      // decision; applying its strict threshold here suppresses wide-lane
      // conditioning and can make raw ambiguity precision substantially worse.
      if (!lane_result.valid || lane_ratio < lambda_ratio_threshold)
      {
        lane_pairs.erase(lane_pairs.begin() + worst_index);
        lane_covariance_indices.erase(
            lane_covariance_indices.begin() + worst_index);
        continue;
      }

      const double lane_sigma =
          std::max(fixed_ambiguity_sigma_cycles, 1.0e-6);
      const auto lane_noise =
          gtsam::noiseModel::Isotropic::Sigma(1, lane_sigma);
      for (size_t index = 0; index < lane_pairs.size(); ++index)
      {
        const LanePair &pair = lane_pairs[index];
        const long long integer = static_cast<long long>(
            std::llround(lane_result.candidates(index, 0)));
        p_assign->gtSAMgraph.add(ligo::WideLaneAmbiguityFactor(
            pair.primary->state->key, pair.secondary->state->key,
            pair.primary->state->wavelength,
            pair.secondary->state->wavelength, integer, lane_noise));
        fixed_wide_lanes_.insert({pair.primary->state->key,
                                  pair.secondary->state->key});
      }
      gtsam::FixedLagSmoother::KeyTimestampMap fixed_timestamps;
      fixed_timestamps[E(0)] = current_smoother_timestamp_;
      fixed_timestamps[P(0)] = current_smoother_timestamp_;
      for (const LanePair &pair : lane_pairs)
      {
        fixed_timestamps[pair.primary->state->key] = current_smoother_timestamp_;
        fixed_timestamps[pair.secondary->state->key] = current_smoother_timestamp_;
      }
      p_assign->smoother->update(p_assign->gtSAMgraph, gtsam::Values(),
                                 fixed_timestamps);
      p_assign->gtSAMgraph.resize(0);
      p_assign->isamCurrentEstimate = p_assign->smoother->calculateEstimate();
      ROS_INFO_STREAM("[RTK-WL] FIX SUCCESS fixed=" << lane_pairs.size()
                      << " ratio=" << lane_ratio
                      << "; continuing with conditional raw/NL resolution");
      break;
    }
    catch (const std::exception &exception)
    {
      ROS_WARN_STREAM_THROTTLE(
          5.0, "[RTK-WL] covariance unavailable; wide-lane stage skipped: "
                   << exception.what());
      break;
    }
  }

  // Stage 2: after any accepted wide-lane constraints have been committed,
  // resolve the raw integers using their updated conditional covariance. This
  // is the narrow-lane stage of the hierarchy.
  const size_t minimum = static_cast<size_t>(std::max(2, lambda_min_ambiguities));
  if (eligible.size() < minimum)
  {
    ambiguity_fix_status = waiting_for_lock > 0 ? "WAITING_FOR_LOCK" :
                           integer_solution_available ? "FIXED_HOLD" :
                           "TOO_FEW_ELIGIBLE";
    updateRtkSolutionType();
    if (rtk_debug && isRtkDiagnosticEpoch(rtk_synchronized_epochs,
                                          rtk_debug_epoch_interval))
      ROS_INFO_STREAM(
          "[RTK-FLOAT] status=" << ambiguity_fix_status
          << " active_float=" << active_float
          << " active_fixed=" << active_fixed
          << " waiting_for_lock=" << waiting_for_lock
          << " lambda_eligible=" << eligible.size()
          << " required=" << minimum);
    return false;
  }

  ++rtk_fix_attempts;
  const bool verbose_attempt =
      rtk_debug && isRtkDiagnosticEpoch(rtk_fix_attempts,
                                        rtk_debug_epoch_interval);
  ambiguity_fix_status = "LAMBDA_TESTING";
  updateRtkSolutionType();
  if (verbose_attempt)
    ROS_INFO_STREAM("[RTK-LAMBDA] attempt=" << rtk_fix_attempts
                    << " eligible=" << eligible.size()
                    << " minimum=" << minimum
                    << " ratio_threshold=" << lambda_ratio_threshold
                    << " max_std_cycles=" << lambda_max_std_cycles);

  Eigen::VectorXd cached_floating;
  Eigen::MatrixXd cached_covariance;
  std::vector<size_t> covariance_indices(eligible.size());
  std::iota(covariance_indices.begin(), covariance_indices.end(), 0);

  // Partial ambiguity resolution: remove the least precise ambiguity and retry
  // rather than rejecting an otherwise strong subset. The expensive joint
  // marginal is evaluated once; each retry uses its exact principal submatrix.
  while (eligible.size() >= minimum)
  {
    try
    {
      if (cached_floating.size() == 0)
      {
        gtsam::KeyVector keys;
        keys.reserve(eligible.size());
        for (const EligibleAmbiguity &ambiguity : eligible)
          keys.push_back(ambiguity.state->key);
        const gtsam::JointMarginal joint =
            p_assign->optimizer().jointMarginalCovariance(keys);

        // Ambiguities are stored in metres in the graph. LAMBDA requires
        // cycles, so scale the full mean and covariance only once.
        cached_floating.resize(eligible.size());
        cached_covariance.resize(eligible.size(), eligible.size());
        for (size_t row = 0; row < eligible.size(); ++row)
        {
          cached_floating[row] =
              p_assign->isamCurrentEstimate.at<gtsam::Vector1>(
                  eligible[row].state->key)[0] /
              eligible[row].state->wavelength;
          for (size_t column = 0; column < eligible.size(); ++column)
            cached_covariance(row, column) =
                joint.at(eligible[row].state->key,
                         eligible[column].state->key)(0, 0) /
                (eligible[row].state->wavelength *
                 eligible[column].state->wavelength);
        }
      }

      Eigen::VectorXd floating(eligible.size());
      Eigen::MatrixXd covariance(eligible.size(), eligible.size());
      for (size_t row = 0; row < eligible.size(); ++row)
      {
        floating[row] = cached_floating[covariance_indices[row]];
        for (size_t column = 0; column < eligible.size(); ++column)
          covariance(row, column) = cached_covariance(
              covariance_indices[row], covariance_indices[column]);
      }
      size_t worst_index = 0;
      double worst_std = -1.0;
      for (size_t row = 0; row < eligible.size(); ++row)
      {
        const double standard_deviation =
            covariance(row, row) > 0.0
                ? std::sqrt(covariance(row, row))
                : std::numeric_limits<double>::infinity();
        if (standard_deviation > worst_std)
        {
          worst_std = standard_deviation;
          worst_index = row;
        }
        if (verbose_attempt)
          ROS_INFO_STREAM(
              "[RTK-FLOAT] key="
              << gtsam::DefaultKeyFormatter(eligible[row].state->key)
              << " ref=" << sat2str(std::get<0>(eligible[row].id))
              << " sat=" << sat2str(std::get<1>(eligible[row].id))
              << " band=" << rtkBandName(
                     static_cast<RtkSignalBand>(std::get<2>(eligible[row].id)))
              << " lock_epochs=" << eligible[row].state->consecutive_epochs
              << " dd_observations="
              << eligible[row].state->dd_observation_count
              << " float_cycles=" << std::fixed << std::setprecision(4)
              << floating[row]
              << " nearest_integer_distance_cycles="
              << std::abs(floating[row] - std::round(floating[row]))
              << " std_cycles=" << standard_deviation
              << " latest_prefit_residual_m="
              << (eligible[row].state->latest_geometry +
                  floating[row] * eligible[row].state->wavelength -
                  eligible[row].state->latest_measured));
      }

      double maximum_absolute_correlation = 0.0;
      for (size_t row = 0; row < eligible.size(); ++row)
        for (size_t column = row + 1; column < eligible.size(); ++column)
        {
          const double denominator =
              std::sqrt(std::max(covariance(row, row), 0.0) *
                        std::max(covariance(column, column), 0.0));
          if (denominator > 0.0)
            maximum_absolute_correlation = std::max(
                maximum_absolute_correlation,
                std::abs(covariance(row, column) / denominator));
        }
      if (verbose_attempt)
        ROS_INFO_STREAM("[RTK-FLOAT] subset=" << eligible.size()
                        << " max_abs_correlation="
                        << maximum_absolute_correlation
                        << " worst_std_cycles=" << worst_std);

      if (!covariance.allFinite())
      {
        if (verbose_attempt)
          ROS_WARN_STREAM(
              "[RTK-LAMBDA] non-finite covariance; removing key="
              << gtsam::DefaultKeyFormatter(eligible[worst_index].state->key)
              << " subset_before=" << eligible.size());
        ambiguity_fix_status = "REJECTED_SOLVER";
        eligible.erase(eligible.begin() + worst_index);
        covariance_indices.erase(covariance_indices.begin() + worst_index);
        continue;
      }

      const LambdaResult result =
          LambdaAmbiguityResolver::solve(floating, covariance, 2);
      if (!result.valid || result.squared_norms.size() < 2)
      {
        if (verbose_attempt)
          ROS_WARN_STREAM("[RTK-LAMBDA] solver rejected subset="
                          << eligible.size() << "; removing weakest key="
                          << gtsam::DefaultKeyFormatter(
                                 eligible[worst_index].state->key));
        ambiguity_fix_status = "REJECTED_SOLVER";
        eligible.erase(eligible.begin() + worst_index);
        covariance_indices.erase(covariance_indices.begin() + worst_index);
        continue;
      }

      // Compute diagnostics immediately after the two ILS candidates exist.
      // Precision and CN gates may reject this subset, but its ratio remains
      // valuable for explaining the rejection and must not be reported as 0.
      last_lambda_ratio = result.squared_norms[1] /
                          std::max(result.squared_norms[0], 1.0e-12);

      double contaminated_component = 0.0;
      last_lambda_cn_success_lower_bound =
          LambdaAmbiguityResolver::contaminatedNormalSuccessLowerBound(
              result.decorrelated_conditional_variances,
              lambda_cn_contamination_probability,
              lambda_cn_variance_scale,
              &last_lambda_gaussian_success_lower_bound,
              &contaminated_component);
      if (verbose_attempt ||
          (lambda_enable_cn_success_bound &&
           last_lambda_cn_success_lower_bound <
               lambda_min_success_lower_bound))
        ROS_INFO_STREAM(
            "[RTK-SUCCESS] subset=" << eligible.size()
            << " gaussian_lb=" << std::setprecision(10)
            << last_lambda_gaussian_success_lower_bound
            << " ratio=" << last_lambda_ratio
            << " contaminated_component=" << contaminated_component
            << " cn_lb=" << last_lambda_cn_success_lower_bound
            << " epsilon=" << lambda_cn_contamination_probability
            << " variance_scale=" << lambda_cn_variance_scale
            << " required=" << lambda_min_success_lower_bound);

      if (worst_std > lambda_max_std_cycles)
      {
        // The bound is logged first for diagnosis; the established precision
        // gate still has priority over ratio/success-bound acceptance.
        if (verbose_attempt)
          ROS_WARN_STREAM(
              "[RTK-LAMBDA] precision gate rejected key="
              << gtsam::DefaultKeyFormatter(eligible[worst_index].state->key)
              << " std_cycles=" << worst_std
              << " limit=" << lambda_max_std_cycles
              << " subset_before=" << eligible.size());
        ambiguity_fix_status = "REJECTED_PRECISION";
        eligible.erase(eligible.begin() + worst_index);
        covariance_indices.erase(covariance_indices.begin() + worst_index);
        continue;
      }

      if (lambda_enable_cn_success_bound &&
          last_lambda_cn_success_lower_bound <
              lambda_min_success_lower_bound)
      {
        ambiguity_fix_status = "REJECTED_SUCCESS_BOUND";
        eligible.erase(eligible.begin() + worst_index);
        covariance_indices.erase(covariance_indices.begin() + worst_index);
        continue;
      }

      if (!std::isfinite(last_lambda_ratio) ||
          last_lambda_ratio < lambda_ratio_threshold)
      {
        if (verbose_attempt)
          ROS_WARN_STREAM(
              "[RTK-LAMBDA] ratio gate rejected subset=" << eligible.size()
              << " best_norm=" << result.squared_norms[0]
              << " second_norm=" << result.squared_norms[1]
              << " ratio=" << last_lambda_ratio
              << " required=" << lambda_ratio_threshold
              << "; removing weakest key="
              << gtsam::DefaultKeyFormatter(
                     eligible[worst_index].state->key));
        ambiguity_fix_status = "REJECTED_RATIO";
        eligible.erase(eligible.begin() + worst_index);
        covariance_indices.erase(covariance_indices.begin() + worst_index);
        continue;
      }

      for (size_t index = 0; index < eligible.size(); ++index)
      {
        AmbiguityState &ambiguity = *eligible[index].state;
        ambiguity.fixed_integer =
            static_cast<long long>(std::llround(result.candidates(index, 0)));
        ambiguity.fixed = true;
        const double fixed_value =
            static_cast<double>(ambiguity.fixed_integer) * ambiguity.wavelength;
        const double sigma = std::max(
            fixed_ambiguity_sigma_cycles * ambiguity.wavelength, 1.0e-6);
        p_assign->gtSAMgraph.add(gtsam::PriorFactor<gtsam::Vector1>(
            ambiguity.key, gtsam::Vector1(fixed_value),
            gtsam::noiseModel::Isotropic::Sigma(1, sigma)));
        ROS_INFO_STREAM(
            "[RTK-LAMBDA] FIXED key=" << gtsam::DefaultKeyFormatter(ambiguity.key)
            << " ref=" << sat2str(std::get<0>(eligible[index].id))
            << " sat=" << sat2str(std::get<1>(eligible[index].id))
            << " band=" << rtkBandName(
                   static_cast<RtkSignalBand>(std::get<2>(eligible[index].id)))
            << " float_cycles=" << std::fixed << std::setprecision(4)
            << floating[index]
            << " integer_cycles=" << ambiguity.fixed_integer
            << " correction_cycles="
            << (static_cast<double>(ambiguity.fixed_integer) - floating[index])
            << " fixed_m=" << fixed_value);
      }
      // Fix-and-hold: commit integer priors and immediately recalculate the
      // navigation estimate before Evaluate() exports it.
      gtsam::FixedLagSmoother::KeyTimestampMap fixed_timestamps;
      fixed_timestamps[E(0)] = current_smoother_timestamp_;
      fixed_timestamps[P(0)] = current_smoother_timestamp_;
      for (const EligibleAmbiguity &ambiguity : eligible)
        fixed_timestamps[ambiguity.state->key] = current_smoother_timestamp_;
      p_assign->smoother->update(p_assign->gtSAMgraph, gtsam::Values(),
                                 fixed_timestamps);
      p_assign->gtSAMgraph.resize(0);
      p_assign->isamCurrentEstimate = p_assign->smoother->calculateEstimate();
      integer_solution_available = true;
      ++rtk_fix_successes;
      rtk_fixed_ambiguity_count += eligible.size();
      rtk_float_ambiguity_count -= std::min(rtk_float_ambiguity_count,
                                            eligible.size());
      ambiguity_fix_status = "FIX_SUCCESS";
      updateRtkSolutionType();
      ROS_INFO_STREAM("[RTK-LAMBDA] FIX SUCCESS attempt=" << rtk_fix_attempts
                      << " fixed=" << eligible.size()
                      << " ratio=" << last_lambda_ratio
                      << " best_norm=" << result.squared_norms[0]
                      << " second_norm=" << result.squared_norms[1]
                      << " successful_fixes=" << rtk_fix_successes);
      return true;
    }
    catch (const std::exception &exception)
    {
      ROS_WARN_STREAM_THROTTLE(
          5.0, "[RTK-LAMBDA] covariance unavailable; FLOAT retained: "
                   << exception.what());
      ambiguity_fix_status = "COVARIANCE_UNAVAILABLE";
      updateRtkSolutionType();
      return false;
    }
  }
  if (verbose_attempt)
    ROS_WARN_STREAM("[RTK-LAMBDA] NO FIX: status=" << ambiguity_fix_status
                    << " attempt=" << rtk_fix_attempts
                    << " last_ratio=" << last_lambda_ratio
                    << " active_float=" << rtk_float_ambiguity_count
                    << " active_fixed=" << rtk_fixed_ambiguity_count);
  return false;
}

void GNSSProcess::updateRtkSolutionType()
{
  const bool has_current_float_solution =
      use_dd_carrier_phase && rtk_dd_added_this_epoch_ &&
      (rtk_float_ambiguity_count + rtk_fixed_ambiguity_count > 0);
  // FIXED_HOLD remains a fixed carrier solution because a previously
  // accepted integer constraint is still active in the graph.
  const bool has_active_integer_constraint =
      has_current_float_solution && integer_solution_available &&
      rtk_fixed_ambiguity_count > 0;

  if (!has_current_float_solution)
    rtk_solution_type = "STANDARD";
  else if (has_active_integer_constraint)
    rtk_solution_type = "FIXED";
  else
    rtk_solution_type = "FLOAT";
}

bool GNSSProcess::AddFactor(gtsam::Rot3 rel_rot, gtsam::Point3 rel_pos, gtsam::Vector3 rel_vel, Eigen::Vector3d state_gravity, double delta_t, double time_current,
                Eigen::Vector3d ba, Eigen::Vector3d bg, Eigen::Vector3d pos, Eigen::Vector3d vel, Eigen::Vector3d acc, Eigen::Vector3d omg, Eigen::Matrix3d rot)
{
  // This method only assembles the current graph update. Evaluate() owns the
  // subsequent iSAM2 float update and optional integer-fix update.
  double rcv_dt[4];
  bool rcv_sys[4];
  rcv_sys[0] = false; rcv_sys[1] = false; rcv_sys[2] = false; rcv_sys[3] = false;
  double rcv_ddt;
  invalid_lidar = false;
  normalizeLidarInformation();
  // sqrt_lidar.block<6, 6>(3, 3) *= 2;
  if (nolidar_cur && !nolidar) nolidar_cur = false;
  predictReceiverClock(delta_t, rcv_dt, rcv_ddt);

  const std::vector<ObsPtr> &curr_obs = gnss_meas_buf[0];
  const std::vector<EphemBasePtr> &curr_ephem = gnss_ephem_buf[0];

  // Stage 1: find an earlier continuous carrier observation for each current
  // satellite. These pairs feed the legacy time-differenced carrier factors.
  std::map<sat_first, std::map<uint32_t, double[6]> >::reverse_iterator it;
  
  std::deque<uint32_t> pair_sat_copy;
  // std::deque<uint32_t>().swap(pair_sat_copy);

  std::deque<double> meas_sats, meas_sats_final;
  // std::deque<double> meas_cov_sats; //, meas_cov_sats_final;
  // std::deque<double> meas_time_sats, meas_time_sats_final;
  std::deque<int> meas_index_sats, meas_index_sats_final;
  std::deque<Eigen::Vector3d> meas_RTex_sats, meas_RTex_sats_final;
  std::deque<Eigen::Vector3d> meas_svpos_sats, meas_svpos_sats_final;
  
  for (uint32_t j = 0; j < curr_obs.size(); j++) //   && j < 10
  {
    std::map<uint32_t, double[6]>::iterator it_old; // t_old_best, 
    double meas;
    // double meas_cov;
    double meas_time;
    int meas_index;
    Eigen::Vector3d meas_svpos;
    Eigen::Vector3d RTex_sats;
    // Eigen::Vector3d best_svpos;
    // if (pair_sat.size() > 0)
    // if (curr_obs[j]->cp_std[freq_idx] < p_assign->gnss_cp_std_threshold)
    {
      // if (j == pair_sat.front())
      // if (curr_obs[j]->cp[freq_idx] > 10)
      {
        bool cp_found = false;
        for (it = sat2cp.rbegin(); it != sat2cp.rend(); it++)
        {
          it_old = it->second.find(curr_obs[j]->sat); // the same satellite
          // it_old_best = it->second.find(curr_obs[best_sat]->sat);
          if (it_old != it->second.end()) // && it_old_best != it->second.end())
          {
            if (it->first.timecur >= p_assign->sat_track_time[curr_obs[j]->sat])
            {
            // if ((time_current - it->first.timecur) / gnss_sample_period <= p_assign->sat_track_status[curr_obs[best_sat]->sat] - p_assign->gnss_track_num_threshold &&
            // if ((time_current - it->first.timecur) / gnss_sample_period <= p_assign->sat_track_status[curr_obs[j]->sat]) //- p_assign->gnss_track_num_threshold)
            if (time_current > p_assign->sat_track_time[curr_obs[j]->sat] && p_assign->sat_track_status[curr_obs[j]->sat] > 0) //- p_assign->gnss_track_num_threshold)
            {
              cp_found = true;
              meas = it_old->second[0]; // - it_old_best->second[1] + it_old->second[1]); it_old_best->second[0] -
              // meas_cov = (it_old->second[2] * it_old->second[2]); // it_old_best->second[2] * it_old_best->second[2] + 
              meas_time = it->first.timecur;
              meas_index = it->first.frame_num;
              RTex_sats << it->first.RTex[0], it->first.RTex[1], it->first.RTex[2];
              meas_svpos << it_old->second[3], it_old->second[4], it_old->second[5];
              // best_svpos << it_old_best->second[3], it_old_best->second[4], it_old_best->second[5];
              break;
            }
            }
          }
        }
      
        if (cp_found)
        {
          meas_sats.push_back(meas);
          // meas_cov_sats.push_back(meas_cov);
          // meas_time_sats.push_back(meas_time);
          meas_index_sats.push_back(meas_index);
          meas_svpos_sats.push_back(meas_svpos);
          meas_RTex_sats.push_back(RTex_sats);
          // meas_svpos_best.push_back(best_svpos);
          pair_sat_copy.push_back(j);
        }
        // pair_sat.pop_front();
      }
    }
  }

  std::map<uint32_t, double[6]> curr_cp_map;
  std::vector<double> meas_cp;
  // std::vector<double> cov_cp;
  std::vector<Eigen::Vector3d> sv_pos_pair, sat_svpos;
  double cov_cp_best, meas_cp_best; //, esti_cp_best, 
  // Eigen::Vector3d sv_pos_best;
  std::vector<size_t> factor_id_cur, sys_idx_cp;
  M3D omg_skew;
  omg_skew << SKEW_SYM_MATRX(omg);
  Eigen::Vector3d hat_omg_T = omg_skew * Tex_imu_r;
  for (uint32_t j = 0; j < curr_obs.size(); j++) //   && j < 10
  {
    // Stage 2: calculate primary-frequency satellite corrections, cache the
    // current carrier sample, and add one pseudorange/Doppler factor.
    bool balance = false;
    if (j > curr_obs.size() / 2)
    {
      balance = true;
    }
    const uint32_t sys = satsys(curr_obs[j]->sat, NULL);
    const uint32_t sys_idx = gnss_comm::sys2idx.at(sys);
    GnssPsrDoppMeas(curr_obs[j], curr_ephem[j]); //, latest_gnss_iono_params);
    freq = rtkNavigationFrequency(curr_obs[j], &freq_idx); // save
    const double wavelength = LIGHT_SPEED / freq; // save
    if (curr_obs[j]->cp_std[freq_idx] < p_assign->gnss_cp_std_threshold)
    {
      if (curr_obs[j]->cp[freq_idx] * wavelength > 100)
      {
        curr_cp_map[curr_obs[j]->sat][0] = curr_obs[j]->cp[freq_idx] * wavelength + svdt * LIGHT_SPEED - tgd * LIGHT_SPEED;
        // curr_cp_map[curr_obs[j]->sat][2] = curr_obs[j]->cp_std[freq_idx] * 0.004;
        curr_cp_map[curr_obs[j]->sat][3] = sv_pos[0];
        curr_cp_map[curr_obs[j]->sat][4] = sv_pos[1];
        curr_cp_map[curr_obs[j]->sat][5] = sv_pos[2];
 
        if (pair_sat_copy.size() > 0)
        {
          for (size_t k = 0; k < pair_sat_copy.size(); k++)
          {
            if (j == pair_sat_copy[k])
            {
              meas_cp.push_back(curr_obs[j]->cp[freq_idx] * wavelength + svdt * LIGHT_SPEED - tgd * LIGHT_SPEED);
              sys_idx_cp.push_back(sys_idx);
              meas_sats_final.push_back(meas_sats[k]);
              // cov_cp.push_back(curr_obs[j]->cp_std[freq_idx] * curr_obs[j]->cp_std[freq_idx] * 0.004 * 0.004);
              // meas_cov_sats_final.push_back(meas_cov_sats[k]);
              sv_pos_pair.push_back(sv_pos);
              meas_svpos_sats_final.push_back(meas_svpos_sats[k]);
              // meas_time_sats_final.push_back(meas_time_sats[k]);
              meas_index_sats_final.push_back(meas_index_sats[k]);
              meas_RTex_sats_final.push_back(meas_RTex_sats[k]);
              break;
              // pair_sat_copy.pop_front();
            }
          }
        }
      }
    }
    /////////////////////////////////
    double values[27];
    values[0] = Tex_imu_r[0]; values[1] = Tex_imu_r[1]; values[2] = Tex_imu_r[2]; //values[3] = anc_local[0]; values[4] = anc_local[1]; values[5] = anc_local[2];
    values[3] = sv_pos[0]; values[4] = sv_pos[1]; values[5] = sv_pos[2]; values[6] = sv_vel[0]; values[7] = sv_vel[1]; values[8] = sv_vel[2];
    values[9] = svdt; values[10] = tgd; values[11] = svddt; values[12] = pr_uura; values[13] = dp_uura; values[14] = relative_sqrt_info; // psr_weight_adjust;
    values[15] = p_assign->latest_gnss_iono_params[0]; values[16] = p_assign->latest_gnss_iono_params[1]; values[17] = p_assign->latest_gnss_iono_params[2]; values[18] = p_assign->latest_gnss_iono_params[3]; 
    values[19] = p_assign->latest_gnss_iono_params[4]; values[20] = p_assign->latest_gnss_iono_params[5]; values[21] = p_assign->latest_gnss_iono_params[6]; values[22] = p_assign->latest_gnss_iono_params[7]; 
    values[23] = time_current; values[24] = freq; values[25] = psr_meas_hatch_filter[j]; values[26] = curr_obs[j]->dopp[freq_idx]; //curr_obs[j]->psr[freq_idx]; 
    rcv_sys[sys_idx] = true;
    if (!nolidar)
    { 
      // Local navigation variables plus the persistent ECEF alignment.
      Eigen::Vector3d RTex = rot * Tex_imu_r;
      values[0] = RTex[0]; values[1] = RTex[1]; values[2] = RTex[2];
      if (frame_num < delete_thred)
      {      
        p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorNoR(A(frame_num), B(frame_num), C(frame_num), E(0), P(0), balance, values, sys_idx, rot * hat_omg_T, p_assign->robustpsrdoppNoise_init));
      }
      else
      {
        p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorNoR(A(frame_num), B(frame_num), C(frame_num), E(0), P(0), balance, values, sys_idx, rot * hat_omg_T, p_assign->robustpsrdoppNoise));
      }
      // p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorNoR(A(frame_num), B(frame_num), C(frame_num), E(0), P(0), invalid_lidar, values, sys_idx, rot * hat_omg_T, p_assign->robustpsrdoppNoise));
      // p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactor(R(frame_num), A(frame_num), B(frame_num), C(frame_num), E(0), P(0), invalid_lidar, values, sys_idx, hat_omg_T, p_assign->robustpsrdoppNoise));
      // p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorPos(A(frame_num), B(frame_num), C(frame_num), E(0), P(0), invalid_lidar, values, sys_idx, rot_pos, hat_omg_T, p_assign->robustpsrdoppNoise));
    }
    else
    {   
      // Direct ECEF navigation variables when LiDAR is unavailable.
      if (frame_num < delete_thred)
      {
        p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorNolidar(R(frame_num), F(frame_num), B(frame_num), C(frame_num), values, sys_idx, hat_omg_T, p_assign->robustpsrdoppNoise_init)); // not work
      }
      else
      {
        p_assign->gtSAMgraph.add(ligo::GnssPsrDoppFactorNolidar(R(frame_num), F(frame_num), B(frame_num), C(frame_num), values, sys_idx, hat_omg_T, p_assign->robustpsrdoppNoise)); // not work
      } 
    }
    factor_id_cur.push_back(id_accumulate);
    id_accumulate += 1;
  }
  sat_first cur_key;
  cur_key.RTex = rot * Tex_imu_r;
  cur_key.timecur = time2sec(curr_obs[0]->time);
  cur_key.frame_num = frame_num;
  sat2cp[cur_key] = curr_cp_map;

  // Stage 3: add synchronized base/rover primary and L5 DD carrier factors.
  addDoubleDifferenceFactors(curr_obs, curr_ephem, rot, time_current,
                             factor_id_cur);
  // if (frame_num < delete_thred)
  // {
  //   p_assign->gtSAMgraph.add(ligo::DdtSmoothFactor(C(frame_num-1), C(frame_num), p_assign->ddtNoise_init));
  //   // p_assign->gtSAMgraph.add(gtsam::PriorFactor<gtsam::Vector1>(C(frame_num), gtsam::Vector1(rcv_ddt), p_assign->ddtNoise));
  //   p_assign->gtSAMgraph.add(ligo::DtDdtFactor(B(frame_num-1), B(frame_num), C(frame_num-1), C(frame_num), rcv_sys, delta_t, p_assign->dtNoise_init)); // not work
  // }
  // else
  // {
    // Stage 4: connect constellation clock biases and common clock drift.
    p_assign->gtSAMgraph.add(ligo::DdtSmoothFactor(C(frame_num-1), C(frame_num), p_assign->ddtNoise));
    // p_assign->gtSAMgraph.add(gtsam::PriorFactor<gtsam::Vector1>(C(frame_num), gtsam::Vector1(rcv_ddt), p_assign->ddtNoise));
  
  p_assign->gtSAMgraph.add(ligo::DtDdtFactor(B(frame_num-1), B(frame_num), C(frame_num-1), C(frame_num), rcv_sys, delta_t, p_assign->dtNoise)); // not work
  // }
  {
  // if (frame_num > 1)
  {
    p_assign->factor_id_frame[frame_num-1-frame_delete].push_back(id_accumulate+1);
    p_assign->factor_id_frame[frame_num-1-frame_delete].push_back(id_accumulate);
  }
  // else
  // {
    // p_assign->factor_id_frame.push_back(std::vector<size_t>(id_accumulate, id_accumulate+1));
  // }
  }
  // else
  // {
    // p_assign->factor_id_frame[frame_num-1-frame_delete].push_back(id_accumulate+1);
    // p_assign->factor_id_frame[frame_num-1-frame_delete].push_back(id_accumulate); 
  // }
  id_accumulate += 2;
  if (!nolidar)
  {
    // Stage 5: constrain the graph with the current LiDAR/IMU local state.
    bool no_weight = false;
    // if (frame_num < delete_thred)
    // {
      // p_assign->gtSAMgraph.add(ligo::GnssLioFactor(P(0), E(0), R(0), A(0), R(frame_num), A(frame_num), gravity_init, state_gravity, ba, bg, rot, sqrt_lidar, p_assign->odomaNoise)); //LioNoise)); // odomNoiseIMU));
    // }
    // else
    {
      // p_assign->gtSAMgraph.add(ligo::GnssLioHardFactorNoR(A(frame_num), ba, bg, sqrt_lidar, no_weight, p_assign->lio_factor_noise_model)); //LioNoise)); // odomNoiseIMU));
      p_assign->gtSAMgraph.add(ligo::GnssLioFactor(P(0), E(0), R(frame_num), A(frame_num), O(frame_num), G(frame_num), gravity_init, state_gravity, pos, vel, rot, ba, bg, acc, omg, sqrt_lidar, p_assign->lio_factor_noise_model)); //LioNoise)); // odomNoiseIMU));
    }
      // p_assign->gtSAMgraph.add(ligo::GnssLioHardFactor(R(frame_num), A(frame_num), ba, bg, rot, sqrt_lidar, no_weight, p_assign->lio_factor_noise_model)); //LioNoise)); // odomNoiseIMU));
    factor_id_cur.push_back(id_accumulate);
    id_accumulate += 1;    
  }
  else
  {
    // In no-LiDAR mode use IMU preintegration between consecutive ECEF states.
    p_assign->gtSAMgraph.add(ligo::GnssLioFactorNolidar(R(frame_num-1), F(frame_num-1), R(frame_num), F(frame_num), rel_rot, rel_pos, rel_vel, 
                  state_gravity, delta_t, ba, bg, pre_integration, p_assign->odomNoiseIMU));
    p_assign->factor_id_frame[frame_num-1-frame_delete].push_back(id_accumulate);
    id_accumulate += 1;
  }
  p_assign->initialEstimate.insert(C(frame_num), gtsam::Vector1(rcv_ddt));
  p_assign->initialEstimate.insert(B(frame_num), gtsam::Vector4(rcv_dt[0], rcv_dt[1], rcv_dt[2], rcv_dt[3]));  

  // Stage 6: add time-differenced rover carrier factors. A continuous carrier
  // ambiguity cancels between the stored and current observations.
  for (uint32_t j = 0; j < meas_index_sats_final.size(); j++)
  {
    double values[11];
    values[0] = Tex_imu_r[0]; values[1] = Tex_imu_r[1]; values[2] = Tex_imu_r[2]; // values[3] = anc_local[0]; values[4] = anc_local[1]; values[5] = anc_local[2];
    values[3] = meas_svpos_sats_final[j][0]; values[4] = meas_svpos_sats_final[j][1]; values[5] = meas_svpos_sats_final[j][2]; 
    // values[9] = meas_svpos_sats_final[j][0]; values[10] = meas_svpos_sats_final[j][1]; values[11] = meas_svpos_sats_final[j][2];
    // values[12] = sv_pos_best[0]; values[13] = sv_pos_best[1]; values[14] = sv_pos_best[2]; 
    values[6] = sv_pos_pair[j][0]; values[7] = sv_pos_pair[j][1]; values[8] = sv_pos_pair[j][2];
    values[9] = meas_cp[j] - meas_sats_final[j]; values[10] = cp_weight; //_adjust; 
    // values[14] = rcv_dt[0] - p_assign->isamCurrentEstimate.at<gtsam::Vector4>(B(meas_index_sats_final[j]))[0] + dt_com;
    if (!nolidar)
    {
      Eigen::Vector3d RTex1 = rot * Tex_imu_r;
      values[0] = RTex1[0]; values[1] = RTex1[1]; values[2] = RTex1[2]; 
      if (frame_num < delete_thred)
      {
        p_assign->gtSAMgraph.add(ligo::GnssCpFactorNoR(E(0), P(0), A(meas_index_sats_final[j]), A(frame_num), B(meas_index_sats_final[j]), B(frame_num), sys_idx_cp[j], invalid_lidar, values, meas_RTex_sats_final[j], p_assign->robustcpNoise_init));
      }
      else
      {
        p_assign->gtSAMgraph.add(ligo::GnssCpFactorNoR(E(0), P(0), A(meas_index_sats_final[j]), A(frame_num), B(meas_index_sats_final[j]), B(frame_num), sys_idx_cp[j], invalid_lidar, values, meas_RTex_sats_final[j], p_assign->robustcpNoise));
      }
      // p_assign->gtSAMgraph.add(ligo::GnssCpFactorNoR(E(0), P(0), A(meas_index_sats_final[j]), A(frame_num), B(meas_index_sats_final[j]), B(frame_num), sys_idx_cp[j], invalid_lidar, values, meas_RTex_sats_final[j], p_assign->robustcpNoise));
    }
    else
    {
      if (frame_num < delete_thred)
      {
        p_assign->gtSAMgraph.add(ligo::GnssCpFactorNolidar(R(meas_index_sats_final[j]), F(meas_index_sats_final[j]), R(frame_num), F(frame_num), B(meas_index_sats_final[j]), B(frame_num), sys_idx_cp[j], values, p_assign->robustcpNoise_init)); // not work
      }
      else
      {// p_assign->gtSAMgraph.add(ligo::GnssCpFactorNolidar(R(meas_index_sats_final[j]), F(meas_index_sats_final[j]), R(frame_num), F(frame_num), sys_idx_cp[j], values, p_assign->robustcpNoise)); // not work
        p_assign->gtSAMgraph.add(ligo::GnssCpFactorNolidar(R(meas_index_sats_final[j]), F(meas_index_sats_final[j]), R(frame_num), F(frame_num), B(meas_index_sats_final[j]), B(frame_num), sys_idx_cp[j], values, p_assign->robustcpNoise)); // not work
      }// Eigen::Matrix3d rot_before = p_assign->isamCurrentEstimate.at<gtsam::Rot3>(R(meas_index_sats_final[j])).matrix();
      // p_assign->gtSAMgraph.add(ligo::GnssCpFactorNolidarPos(F(meas_index_sats_final[j]), F(frame_num), values, rot_before, rot_pos, p_assign->robustcpNoise)); // not work
    }
    // factor_id_cur.push_back(id_accumulate);
    p_assign->factor_id_frame[meas_index_sats_final[j]-frame_delete].push_back(id_accumulate);
    id_accumulate += 1;
  }

  {
    // Ownership lists allow runISAM2opt() to remove factors with old frames.
    p_assign->factor_id_frame.push_back(factor_id_cur);
    std::vector<size_t>().swap(factor_id_cur);
  }
  // if (meas_index_sats_final.size() < 4)
  // {
  //   runISAM2opt();
  //   frame_num ++;
  //   return false;
  // }
  return true;
}

// --------------------------------------------------------------------------
// Initial graph priors
// --------------------------------------------------------------------------

void GNSSProcess::SetInit()
{
  if (!nolidar)
  {
    // Local mode anchors the global transform and initializes local navigation,
    // gravity, IMU terms, and receiver-clock states.
    // Eigen::Matrix3d R_enu_local_;
    // R_enu_local_ = R_ecef_enu; // * Rot_gnss_init; // * Eigen::AngleAxisd(yaw_enu_local, Eigen::Vector3d::UnitZ()) 
    // prior factor 
    Eigen::Matrix<double, 6, 1> init_vel_bias_vector;
    Eigen::Matrix<double, 12, 1> init_others_vector;
    // init_vel_bias_vector.block<3,1>(0,0) = Rot_gnss_init.transpose() * pos_window[wind_size];
    if (robust_initialization)
    {
      init_vel_bias_vector.block<3,1>(0,0) = pos_window[wind_size];
      init_vel_bias_vector.block<3,1>(3,0) = vel_window[wind_size];
    }
    else
    {
      init_vel_bias_vector.block<3,1>(0,0) = Eigen::Vector3d::Zero();
      init_vel_bias_vector.block<3,1>(3,0) = Eigen::Vector3d::Zero();
    }
    init_others_vector.block<3,1>(0,0) = Eigen::Vector3d::Zero(); // vel_window[wind_size];
    init_others_vector.block<3,1>(3,0) = Eigen::Vector3d::Zero(); // vel_window[wind_size];
    init_others_vector.block<3,1>(6,0) = Eigen::Vector3d::Zero(); // vel_window[wind_size];
    init_others_vector.block<3,1>(9,0) = Eigen::Vector3d::Zero(); // vel_window[wind_size];
    // dt[0] = para_rcv_dt[wind_size*4]; dt[1] = para_rcv_dt[wind_size*4+1], dt[2] = para_rcv_dt[wind_size*4+2], dt[3] = para_rcv_dt[wind_size*4+3];
    // ddt = para_rcv_ddt[wind_size];
    p_assign->initialEstimate.insert(R(0), gtsam::Rot3(Rot_gnss_init)); //.transpose() * rot_window[wind_size]));
    p_assign->initialEstimate.insert(G(0), gtsam::Vector3(gravity_init)); //.transpose() * rot_window[wind_size]));
    // p_assign->initialEstimate.insert(F(0), gtsam::Vector12(init_vel_bias_vector));
    p_assign->initialEstimate.insert(A(0), gtsam::Vector6(init_vel_bias_vector));
    p_assign->initialEstimate.insert(O(0), gtsam::Vector12(init_others_vector));
    // p_assign->initialEstimate.insert(B(0), gtsam::Vector4(para_rcv_dt[wind_size*4], para_rcv_dt[wind_size*4+1], para_rcv_dt[wind_size*4+2], para_rcv_dt[wind_size*4+3]));
    p_assign->initialEstimate.insert(B(0), gtsam::Vector4(
        para_rcv_dt[4*wind_size], para_rcv_dt[4*wind_size+1],
        para_rcv_dt[4*wind_size+2], para_rcv_dt[4*wind_size+3]));
    // p_assign->initialEstimate.insert(C(0), gtsam::Vector1(para_rcv_ddt[wind_size]));
    p_assign->initialEstimate.insert(C(0), gtsam::Vector1(para_rcv_ddt[0])); //(163.119147)); //(161.874045) 
    // p_assign->initialEstimate.insert(Y(0), gtsam::Vector1(yaw_enu_local));
    p_assign->initialEstimate.insert(E(0), gtsam::Vector3(anc_ecef[0], anc_ecef[1], anc_ecef[2]));
    // cout << anc_ecef.transpose() << endl;
    p_assign->initialEstimate.insert(P(0), gtsam::Rot3(R_ecef_enu));

    const double roll_pitch_sigma =
        alignment_roll_pitch_prior_deg * M_PI / 180.0;
    const double yaw_sigma = alignment_yaw_prior_deg * M_PI / 180.0;
    const auto alignment_rotation_prior = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector3() << roll_pitch_sigma, roll_pitch_sigma, yaw_sigma).finished());
    const auto alignment_anchor_prior = gtsam::noiseModel::Isotropic::Sigma(
        3, alignment_anchor_prior_m);
    gtsam::PriorFactor<gtsam::Rot3> init_rot_ext(
        P(0), gtsam::Rot3(R_ecef_enu), alignment_rotation_prior);
    gtsam::PriorFactor<gtsam::Vector3> init_pos_ext(
        E(0), gtsam::Vector3(anc_ecef[0], anc_ecef[1], anc_ecef[2]),
        alignment_anchor_prior);
    // gtsam::PriorFactor<gtsam::Vector4> init_dt(B(0), gtsam::Vector4(para_rcv_dt[wind_size*4], para_rcv_dt[wind_size*4+1], para_rcv_dt[wind_size*4+2], para_rcv_dt[wind_size*4+3]), p_assign->priordtNoise);
    gtsam::PriorFactor<gtsam::Vector4> init_dt(B(0), gtsam::Vector4(
        para_rcv_dt[4*wind_size], para_rcv_dt[4*wind_size+1],
        para_rcv_dt[4*wind_size+2], para_rcv_dt[4*wind_size+3]),
        p_assign->priordtNoise);
    // gtsam::PriorFactor<gtsam::Vector1> init_ddt(C(0), gtsam::Vector1(para_rcv_ddt[wind_size]), p_assign->priorddtNoise);
    gtsam::PriorFactor<gtsam::Vector1> init_ddt(C(0), gtsam::Vector1(para_rcv_ddt[0]), p_assign->priorddtNoise); // (161.874045) 163.119147
    gtsam::PriorFactor<gtsam::Rot3> init_rot_(R(0), gtsam::Rot3(Rot_gnss_init), p_assign->priorrotNoise);
    gtsam::PriorFactor<gtsam::Vector6> init_vel_(A(0), gtsam::Vector6(init_vel_bias_vector), p_assign->priorNoise); // priorposNoise);
    gtsam::PriorFactor<gtsam::Vector12> init_bias_(O(0), gtsam::Vector12(init_others_vector), p_assign->priorBiasNoise); // priorposNoise);
    gtsam::PriorFactor<gtsam::Vector3> init_grav_(G(0), gtsam::Vector3(gravity_init), p_assign->priorGravNoise);
    p_assign->gtSAMgraph.add(init_rot_ext);
    p_assign->gtSAMgraph.add(init_pos_ext);
    p_assign->gtSAMgraph.add(init_dt);
    p_assign->gtSAMgraph.add(init_ddt);
    p_assign->gtSAMgraph.add(init_rot_);
    p_assign->gtSAMgraph.add(init_vel_);
    p_assign->gtSAMgraph.add(init_bias_);
    p_assign->gtSAMgraph.add(init_grav_);
    p_assign->factor_id_frame.push_back(std::vector<size_t>{0, 1, 2, 3, 4, 5, 6, 7});
    id_accumulate += 8;
  }
  else
  {
    // No-LiDAR mode initializes a direct ECEF navigation trajectory.
  //   Eigen::Matrix3d R_enu_local_;
  //   R_enu_local_ = Eigen::AngleAxisd(yaw_enu_local, Eigen::Vector3d::UnitZ());
    // dt[0] = para_rcv_dt[wind_size*4], dt[1] = para_rcv_dt[wind_size*4+1], dt[2] = para_rcv_dt[wind_size*4+2], dt[3] = para_rcv_dt[wind_size*4+3];
    // ddt = para_rcv_ddt[wind_size];
    gtsam::PriorFactor<gtsam::Rot3> init_rot(R(0), gtsam::Rot3(R_ecef_enu * rot_window[wind_size]), p_assign->priorrotNoise); //  * R_enu_local_
    Eigen::Matrix<double, 12, 1> init_vel_bias_vector;
    init_vel_bias_vector.block<3,1>(0,0) = anc_ecef + R_ecef_enu * (pos_window[wind_size] - rot_window[wind_size] * Tex_imu_r); //  * R_enu_local_- pos_window[0]
    init_vel_bias_vector.block<3,1>(3,0) = R_ecef_enu * vel_window[wind_size]; // R_enu_local_ * 
    init_vel_bias_vector.block<6,1>(6,0) = Eigen::Matrix<double, 6, 1>::Zero();
    gtsam::PriorFactor<gtsam::Vector12> init_vel_bias(F(0), gtsam::Vector12(init_vel_bias_vector), p_assign->priorposNoise);
    // gtsam::PriorFactor<gtsam::Vector4> init_dt(B(0), gtsam::Vector4(para_rcv_dt[wind_size*4], para_rcv_dt[wind_size*4+1], para_rcv_dt[wind_size*4+2], para_rcv_dt[wind_size*4+3]), p_assign->priordtNoise);
    gtsam::PriorFactor<gtsam::Vector4> init_dt(B(0), gtsam::Vector4(para_rcv_dt[0], para_rcv_dt[0], para_rcv_dt[0], para_rcv_dt[0]), p_assign->priordtNoise);
    gtsam::PriorFactor<gtsam::Vector1> init_ddt(C(0), gtsam::Vector1(para_rcv_ddt[0]), p_assign->priorddtNoise); // para_rcv_ddt[wind_size]
    p_assign->gtSAMgraph.add(init_rot);
    p_assign->gtSAMgraph.add(init_vel_bias);
    p_assign->gtSAMgraph.add(init_dt);
    p_assign->gtSAMgraph.add(init_ddt);
    p_assign->factor_id_frame.push_back(std::vector<size_t>{0, 1, 2, 3}); //{i * 4, i * 4 + 1, i * 4  + 2, i * 4 + 3});
    p_assign->initialEstimate.insert(R(0), gtsam::Rot3(R_ecef_enu * rot_window[wind_size])); // R_enu_local_ * 
    p_assign->initialEstimate.insert(F(0), gtsam::Vector12(init_vel_bias_vector));
    // p_assign->initialEstimate.insert(B(0), gtsam::Vector4(para_rcv_dt[wind_size*4], para_rcv_dt[wind_size*4+1], para_rcv_dt[wind_size*4+2], para_rcv_dt[wind_size*4+3]));
    p_assign->initialEstimate.insert(B(0), gtsam::Vector4(para_rcv_dt[0], para_rcv_dt[0], para_rcv_dt[0], para_rcv_dt[0]));
    p_assign->initialEstimate.insert(C(0), gtsam::Vector1(para_rcv_ddt[0])); // para_rcv_ddt[wind_size]
    id_accumulate += 4;
  }
}
