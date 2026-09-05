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

#pragma once
#include "GNSS_Initialization.h"
#include "GNSS_Assignment.h"
#include "BaseStationData.h"

#include <functional>
#include <set>
#include <string>
#include <tuple>
#include <utility>

using namespace gnss_comm;

// Maximum number of buffered GNSS epochs used by coarse initialization.
constexpr int GNSS_ALIGNMENT_WINDOW_MAX = 200;

/**
 * GNSS/LiDAR/IMU factor-graph front end.
 *
 * Lifecycle:
 *   1. processGNSS() filters rover observations and fills the initialization
 *      window until GNSSLIAlign() establishes the local-to-ECEF transform.
 *   2. Evaluate() creates one graph state, calls AddFactor(), runs iSAM2, and
 *      writes the optimized result back to state_output.
 *   3. If synchronized base data are enabled, multi-frequency double-difference
 *      ambiguities are estimated as floats and conditionally fixed by LAMBDA.
 *
 * Graph-key convention used by this class:
 *   A(k): local position/velocity       R(k): attitude
 *   O(k): motion and IMU biases         G(k): gravity
 *   F(k): no-LiDAR ECEF navigation      B(k): constellation clock biases
 *   C(k): receiver clock drift          E(0): ECEF anchor
 *   P(0): local-to-ECEF rotation        n(j): DD carrier ambiguity
 */
class GNSSProcess
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  struct RtkSatelliteDirection
  {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint32_t satellite = 0;
    Eigen::Vector3d local_unit_direction = Eigen::Vector3d::Zero();
  };

  GNSSProcess();
  ~GNSSProcess();
  
  /// Clear all buffers, graph state, ambiguity arcs, and initialization state.
  void Reset();
  /// Supply the eight broadcast ionosphere coefficients used by GNSS factors.
  void inputIonoParams(double ts, const std::vector<double> &iono_params);
  void inputGNSSTimeDiff(const double t_diff);
  /// Load surveyed base coordinates and frequency-tagged carrier observations.
  bool loadBaseStationFile(const std::string &path);
  /// Latest raw rover satellite directions that have usable broadcast ephemerides.
  const std::vector<RtkSatelliteDirection> &rawSatelliteDirections() const
  {
    return raw_satellite_directions_;
  }
  /// Latest front-end-valid rover satellite directions in the local map frame.
  const std::vector<RtkSatelliteDirection> &validSatelliteDirections() const
  {
    return valid_satellite_directions_;
  }
  /// Latest synchronized RTK-candidate directions in the local map frame.
  const std::vector<RtkSatelliteDirection> &rtkSatelliteDirections() const
  {
    return rtk_satellite_directions_;
  }
  using SatelliteNlosTest = std::function<bool(
      const Eigen::Vector3d &, const Eigen::Vector3d &)>;
  /// Register the LiDAR-map LOS classifier used to gate DD candidates.
  void setSatelliteNlosTest(SatelliteNlosTest test)
  {
    satellite_nlos_test_ = std::move(test);
  }
  const std::set<uint32_t> &nlosBlockedSatellites() const
  {
    return nlos_blocked_satellites_;
  }
  /// Longest current carrier tracking arc since the latest detected slip.
  /// Returns a negative value until a satellite has a usable carrier arc.
  double satelliteSlipFreeTrackingSeconds(uint32_t satellite) const;
  /// Unique satellite counts from the latest rover epoch, before and after
  /// front-end measurement validation. These remain available before the
  /// local/ECEF alignment needed by satellite visualization is initialized.
  size_t latestInputSatelliteCount() const
  {
    return latest_input_satellite_count_;
  }
  size_t latestValidSatelliteCount() const
  {
    return latest_valid_satellite_count_;
  }
  /// Filter an incoming rover epoch and either initialize or buffer it for Evaluate().
  void processGNSS(const std::vector<ObsPtr> &gnss_meas, state_output &state);
  /// Estimate the local-to-ECEF alignment from the initialization window.
  bool GNSSLIAlign();
  void updateGNSSStatistics(Eigen::Vector3d &pos);
  void inputpvt(double ts, double lat, double lon, double alt, int float_sol, int diff_sol);
  /// Cache the latest receiver-PVT solution independently of alignment/GT data.
  void inputRtkPvtMeasurement(double ts, double lat, double lon, double alt,
                              int carr_soln, int diff_soln);
  void inputgt(double ts, double lat, double lon, double alt);
  void inputlla(double ts, double lat, double lon, double alt);
  void processIMUOutput(double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity);
  void processIMU(double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity);
  Eigen::Vector3d local2enu(Eigen::Matrix3d enu_rot, Eigen::Vector3d anc, Eigen::Vector3d &pos);
  /// Insert priors for the first graph frame after local/ECEF alignment.
  void SetInit();
  /// Assemble all measurement, clock, motion, carrier, and RTK factors for one epoch.
  bool AddFactor(gtsam::Rot3 rel_rot_, gtsam::Point3 rel_pos_, gtsam::Vector3 rel_v_, Eigen::Vector3d state_gravity, double delta_t, double time_current,
                Eigen::Vector3d ba, Eigen::Vector3d bg,  Eigen::Vector3d pos, Eigen::Vector3d vel, Eigen::Vector3d acc, Eigen::Vector3d omg, Eigen::Matrix3d rot);
  std::map<sat_first, std::map<uint32_t, double[6]>> sat2cp; // 
  std::vector<ObsPtr> gnss_meas_buf[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  std::vector<double> psr_meas_hatch_filter;
  std::vector<EphemBasePtr> gnss_ephem_buf[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Matrix3d rot_window[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Vector3d pos_window[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Vector3d pos_ecef_window[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Vector3d vel_window[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Vector3d omg_window[GNSS_ALIGNMENT_WINDOW_MAX+1]; //
  Eigen::Vector3d Tex_imu_r;
  std::vector<double> pvt_time;
  std::vector<double> lla_time;
  std::vector<Eigen::Vector3d> pvt_holder;
  std::vector<int> diff_holder;
  std::vector<int> float_holder;
  std::vector<Eigen::Vector3d> lla_holder;
  double latest_rtk_pvt_time = std::numeric_limits<double>::quiet_NaN();
  Eigen::Vector3d latest_rtk_pvt_ecef = Eigen::Vector3d::Constant(
      std::numeric_limits<double>::quiet_NaN());
  int latest_rtk_pvt_carr_soln = 0;
  int latest_rtk_pvt_diff_soln = 0;
  bool latest_rtk_pvt_valid = false;
  std::queue<std::vector<ObsPtr>> gnss_msg;

  bool invalid_lidar = false;
  // double dt[4];
  // double ddt; 
  size_t id_accumulate = 0; // 
  size_t frame_delete = 0; // 

  int frame_num = 0; // 
  double last_gnss_time = 0.0; //
  double first_gnss_time = 0.0; //
  double gnss_sample_period = 0.1;

  double diff_t_gnss_local = 0.0;
  // double gnss_cp_std_threshold = 30;
  double gnss_cp_time_threshold = 30;
  Eigen::Vector3d ecef_pos, first_xyz_ecef_pvt, first_xyz_ecef_lla, first_lla_pvt, first_lla_lla;
  Eigen::Matrix3d Rot_gnss_init = Eigen::Matrix3d::Identity();
  bool gnss_ready = false;
  int frame_count = 0; //
  int delete_thred = 0;
  int wind_size = GNSS_ALIGNMENT_WINDOW_MAX;
  int norm_vec_num = 0;
  bool nolidar = false;
  bool nolidar_cur = false;
  std::vector<Eigen::Vector3d> norm_vec_holder;
  // double para_yaw_enu_local[1];
  double para_rcv_dt[(GNSS_ALIGNMENT_WINDOW_MAX+1)*4] = {0}; //
  double para_rcv_ddt[GNSS_ALIGNMENT_WINDOW_MAX+1] = {0}; //
  Eigen::Vector3d anc_ecef, gravity_init;
  Eigen::Vector3d anc_local = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_ecef_enu;
  double yaw_enu_local = 0.0;
  double alignment_roll_pitch_prior_deg = 1.0;
  double alignment_yaw_prior_deg = 5.0;
  double alignment_anchor_prior_m = 5.0;
  bool robust_initialization = true;
  double init_min_horizontal_displacement_m = 5.0;
  double init_min_horizontal_speed_mps = 0.5;
  int init_min_moving_epochs = 20;
  int init_min_valid_spp_epochs = 20;
  int init_max_iterations = 20;
  double init_pseudorange_sigma_m = 3.0;
  double init_doppler_sigma_mps = 0.5;
  double init_huber_k = 1.5;
  double init_anchor_prior_sigma_m = 2.0;
  double init_first_roll_pitch_sigma_deg = 0.2;
  double init_first_yaw_sigma_deg = 180.0;
  double init_lio_position_sigma_m = 0.2;
  double init_lio_velocity_sigma_mps = 0.2;
  double init_lio_attitude_sigma_deg = 0.5;
  double init_max_anchor_std_m = 10.0;
  double init_max_rotation_std_deg = 10.0;
  double init_max_normalized_rms = 5.0;
  bool init_use_dd_carrier_phase = false;
  double init_dd_sigma_floor_m = 0.01;
  double init_dd_ambiguity_prior_sigma_m = 100.0;
  
  /// Commit pending factors, enforce the fixed-lag window, and calculate an estimate.
  void runISAM2opt(void);
  /// Recreate the true fixed-lag smoother after YAML parameters are loaded.
  void configureFixedLagSmoother();
  /// Compute primary-frequency pseudorange/Doppler satellite terms and weights.
  void GnssPsrDoppMeas(const ObsPtr &obs_, const EphemBasePtr &ephem_);
  /// Compute satellite position/velocity for carrier-factor geometry.
  void SvPosCals(const ObsPtr &obs_, const EphemBasePtr &ephem_);
  /// Process one initialized GNSS epoch and export the optimized state.
  bool Evaluate(state_output &state);
  state_output state_const_;
  state_output state_const_last;
  Eigen::Matrix<double, 9, 9> frontend_measurement_covariance =
      Eigen::Matrix<double, 9, 9>::Identity();
  bool frontend_measurement_covariance_valid = false;
  // When false the backend continues optimizing and logging, but its pose,
  // velocity, attitude, gravity, and covariance are not fused into the ESKF.
  bool enable_backend_to_frontend_feedback = true;
  double frontend_position_variance_floor = 0.04;
  double frontend_velocity_variance_floor = 0.04;
  double frontend_attitude_variance_floor = 0.00121847;
  double frontend_measurement_variance_ceiling = 100.0;
  // Inflate the frontend ESKF covariance before forming backend LIO factors.
  double frontend_covariance_scale = 1.0;
  double relative_sqrt_info = 10;
  double cp_weight = 1.0;
  // Base/rover RTK controls. The legacy pseudorange/Doppler path remains on
  // the primary signal; use_secondary/use_l5 apply to the DD carrier path.
  bool use_dd_pseudorange = false;
  bool use_dd_carrier_phase = false;
  bool use_secondary = true;
  bool use_l5 = true;
  bool enable_geometry_free_slip = false;
  double rtk_geometry_free_slip_threshold = 0.1;
  bool enable_melbourne_wubbena_slip = false;
  double rtk_melbourne_wubbena_slip_threshold = 2.0;
  double base_epoch_tolerance = 0.05;
  double rtk_ambiguity_gap_tolerance = 1.5;
  double base_carrier_std_cycles = 0.01;
  // Residual modelling floor only. Each DD factor also propagates the four
  // rover/base carrier-phase standard deviations from its observations.
  double double_difference_sigma_floor = 0.003;
  double double_difference_pseudorange_sigma = 2.0;
  double ambiguity_prior_sigma = 100.0;
  // Optional carrier-DD robustness stages. Each switch supports controlled
  // ablation against the unchanged carrier-only baseline.
  bool rtk_enable_prefit_gate = true;
  double rtk_prefit_gate_sigma = 5.0;
  double rtk_prefit_process_sigma_m = 0.25;
  bool rtk_enable_delayed_ambiguity_admission = true;
  int rtk_ambiguity_admission_epochs = 3;
  bool rtk_backfill_delayed_factors = true;
  bool rtk_enable_satellite_health = true;
  double rtk_health_min_score = 0.20;
  double rtk_health_recovery_rate = 0.10;
  double rtk_health_failure_decay = 0.50;
  double rtk_health_max_sigma_scale = 5.0;
  // Conservative LAMBDA validation and fix-and-hold thresholds.
  bool enable_integer_fixing = true;
  int lambda_min_ambiguities = 4;
  int lambda_min_lock_epochs = 10;
  double lambda_ratio_threshold = 3.0;
  double lambda_max_std_cycles = 0.25;
  bool lambda_enable_cn_success_bound = true;
  double lambda_cn_contamination_probability = 0.02;
  double lambda_cn_variance_scale = 25.0;
  double lambda_min_success_lower_bound = 0.999;
  double fixed_ambiguity_sigma_cycles = 0.001;
  /// Use synchronized receiver PVT to seed the initial ECEF anchor.
  bool use_pvt_initial_position = true;
  bool integer_solution_available = false;
  double last_lambda_ratio = 0.0;
  double last_lambda_gaussian_success_lower_bound = 0.0;
  double last_lambda_cn_success_lower_bound = 0.0;
  size_t rtk_synchronized_epochs = 0;
  size_t rtk_base_epoch_misses = 0;
  size_t rtk_zero_factor_epochs = 0;
  size_t rtk_double_difference_factors = 0;
  size_t rtk_dd_pseudorange_factors = 0;
  size_t rtk_carrier_candidates_epoch = 0;
  size_t rtk_carrier_accepted_epoch = 0;
  size_t rtk_carrier_prefit_rejected_epoch = 0;
  size_t rtk_carrier_health_rejected_epoch = 0;
  size_t rtk_carrier_delayed_epoch = 0;
  double rtk_mean_satellite_health_epoch = 1.0;
  size_t rtk_secondary_factors = 0;
  size_t rtk_l5_factors = 0;
  // Runtime observability for distinguishing synchronized, float, and fixed RTK.
  bool rtk_debug = true;
  int rtk_debug_epoch_interval = 10;
  bool rtk_satellite_visualization = true;
  double rtk_satellite_display_radius = 50.0;
  // LiDAR-map line-of-sight test used by the RViz satellite display.
  bool rtk_satellite_obstruction_detection = true;
  /// Maximum LOS distance [m] searched for obstructing map points.
  double rtk_satellite_obstruction_range = 50.0;
  /// Radius [m] of the point-selection cylinder around a satellite LOS ray.
  double rtk_satellite_obstruction_radius = 0.5;
  /// Per-bin point-density threshold [points/m^3] for a blocked classification.
  double rtk_satellite_obstruction_density = 8.0;
  /// Length [m] of each independent density bin along the LOS cylinder.
  double rtk_satellite_obstruction_bin_length = 1.0;
  /// Near-antenna distance [m] excluded from the obstruction test.
  double rtk_satellite_obstruction_min_range = 2.0;
  size_t rtk_fix_attempts = 0;
  size_t rtk_fix_successes = 0;
  size_t rtk_float_ambiguity_count = 0;
  size_t rtk_fixed_ambiguity_count = 0;
  /// Public carrier-position solution class, independent of LAMBDA diagnostics.
  std::string rtk_solution_type = "STANDARD";
  /// Detailed ambiguity-resolution state for debugging and tuning.
  std::string ambiguity_fix_status = "NOT_ATTEMPTED";
  Eigen::Matrix<double, 24, 24> sqrt_lidar;
  double odo_weight1 = 1.0;
  double odo_weight2 = 1.0;
  double odo_weight3 = 1.0;
  // Eigen::Matrix<double, 3, 3> rot_weight = Eigen::Matrix3d::Identity();
  double odo_weight4 = 2.0;
  double odo_weight5 = 2.0;
  double odo_weight6 = 2.0;
  IntegrationBase* pre_integration = new IntegrationBase{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  GNSSAssignment* p_assign = new GNSSAssignment();
  private:
    // Small lifecycle helpers extracted from the original monolithic loop.
    void clearGnssBuffer(size_t index);
    void shiftInitializationWindow(size_t first_index);
    int firstValidClockBias(const Eigen::Matrix<double, 7, 1> &rough_xyzt) const;
    void initializeFrameEstimate(const state_output &state);
    void updateStateFromEstimate(state_output &state);
    void pruneCarrierPhaseHistoryByFrame();
    void pruneCarrierPhaseHistoryByTime(double time_current);
    /// Restore the legacy feature-count/anisotropy normalization, then apply
    /// the configured covariance inflation without losing its absolute effect.
    void normalizeLidarInformation();
    void predictReceiverClock(double delta_t, double (&rcv_dt)[4], double &rcv_ddt) const;
    /// Refresh raw and front-end-valid sky-view layers for the current rover epoch.
    void updateRoverSatelliteDirections(
        const std::vector<ObsPtr> &raw_observations,
        const std::vector<ObsPtr> &valid_observations,
        const std::vector<EphemBasePtr> &valid_ephemerides,
        const state_output &state);
    void updateSatelliteNlosStatus(const Eigen::Vector3d &receiver_local);
    /// Add raw-frequency and supplementary wide-/narrow-lane carrier DD factors.
    void addDoubleDifferenceFactors(const std::vector<ObsPtr> &observations,
                                    const std::vector<EphemBasePtr> &ephemerides,
                                    const Eigen::Matrix3d &rover_rotation,
                                    double timestamp,
                                    std::vector<size_t> &factor_ids);
    /// Resolve eligible float ambiguities and re-optimize after an accepted fix.
    bool attemptIntegerAmbiguityResolution(double timestamp);
    /// Classify the current epoch as STANDARD, FLOAT, or FIXED.
    void updateRtkSolutionType();

    /// State belonging to one continuous reference/subject/frequency ambiguity arc.
    struct AmbiguityState
    {
      gtsam::Key key = 0;
      double last_timestamp = 0.0;
      double wavelength = 0.0;
      int consecutive_epochs = 1;
      bool fixed = false;
      long long fixed_integer = 0;
      size_t dd_observation_count = 0;
      double latest_measured = 0.0;
      double latest_geometry = 0.0;
    };
    BaseStationData base_station_data_;
    // (reference satellite, subject satellite, RtkSignalBand value).
    using AmbiguityId = std::tuple<uint32_t, uint32_t, uint8_t>;
    std::map<AmbiguityId, AmbiguityState> ambiguities_;
    struct CycleSlipState
    {
      double timestamp = 0.0;
      double arc_start_timestamp = 0.0;
      double geometry_free_sd_m = 0.0;
      double melbourne_wubbena_sd_cycles = 0.0;
    };
    std::map<uint32_t, CycleSlipState> cycle_slip_states_;
    struct CarrierTrackingState
    {
      double last_timestamp = 0.0;
      double arc_start_timestamp = 0.0;
    };
    // Continuous LLI/GF/MW-clean arcs, keyed by satellite and signal band.
    std::map<std::pair<uint32_t, uint8_t>, CarrierTrackingState>
        carrier_tracking_states_;
    struct ProvisionalAmbiguityArc
    {
      struct BufferedMeasurement
      {
        size_t frame_index = 0;
        Eigen::Vector3d antenna_offset = Eigen::Vector3d::Zero();
        Eigen::Vector3d satellite_ecef = Eigen::Vector3d::Zero();
        Eigen::Vector3d reference_ecef = Eigen::Vector3d::Zero();
        double measured_m = 0.0;
        double effective_sigma_m = 0.0;
      };
      double last_timestamp = 0.0;
      int consecutive_epochs = 0;
      double mean_ambiguity_m = 0.0;
      double squared_deviation_sum = 0.0;
      std::vector<BufferedMeasurement> buffered_measurements;
    };
    struct SatelliteHealthState
    {
      double score = 1.0;
      double last_timestamp = 0.0;
    };
    std::map<AmbiguityId, ProvisionalAmbiguityArc> provisional_ambiguities_;
    std::map<uint32_t, SatelliteHealthState> satellite_health_;
    // Raw ambiguity-key pairs whose integer wide-lane difference is held.
    std::set<std::pair<gtsam::Key, gtsam::Key>> fixed_wide_lanes_;
    // Keep one reference satellite per constellation/band until it disappears.
    std::map<std::pair<uint32_t, uint8_t>, uint32_t> reference_satellites_;
    size_t next_ambiguity_id_ = 0;
    bool rtk_dd_added_this_epoch_ = false;
    double current_smoother_timestamp_ = 0.0;
    std::vector<RtkSatelliteDirection> raw_satellite_directions_;
    std::vector<RtkSatelliteDirection> valid_satellite_directions_;
    std::vector<RtkSatelliteDirection> rtk_satellite_directions_;
    SatelliteNlosTest satellite_nlos_test_;
    std::set<uint32_t> nlos_blocked_satellites_;
    size_t latest_input_satellite_count_ = 0;
    size_t latest_valid_satellite_count_ = 0;
 private:
    const ObsPtr obs;
    const EphemBasePtr ephem;
    const std::vector<double> iono_paras;
    int freq_idx = 0;
    double freq = 0.0;
    Eigen::Vector3d sv_pos;
    Eigen::Vector3d sv_vel;
    double svdt, svddt, tgd;
    double pr_uura, dp_uura;
    Eigen::Matrix3d rot_pos;
};

// # endif
