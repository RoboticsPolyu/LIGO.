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

#include "GNSS_Initialization.h"

#include <algorithm>
#include <cmath>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <common_lib.h>
#include <gnss_factor/gnss_psr_dopp_factor.hpp>
#include <gnss_factor/gnss_ddt_smooth_factor.hpp>
#include <gnss_factor/gnss_dt_ddt_factor.hpp>
#include <gnss_factor/gnss_double_diff_carrier_factor.hpp>
#include "RtkSignalUtils.h"
#include <map>
#include <tuple>

GNSSLIInitializer::GNSSLIInitializer(const std::vector<std::vector<ObsPtr>> &gnss_meas_buf_, 
    const std::vector<std::vector<EphemBasePtr>> &gnss_ephem_buf_, const std::vector<double> &iono_params_)
        : gnss_meas_buf(gnss_meas_buf_), gnss_ephem_buf(gnss_ephem_buf_), iono_params(iono_params_)
{
    num_all_meas = 0;
    all_sat_states.clear();
    for (uint32_t i = 0; i < gnss_meas_buf.size(); ++i)
    {
        num_all_meas += gnss_meas_buf[i].size();
        all_sat_states.push_back(sat_states(gnss_meas_buf[i], gnss_ephem_buf[i]));
    }
}

bool GNSSLIInitializer::coarse_localization(Eigen::Matrix<double, 7, 1> &result)
{
    result.setZero();
    std::vector<ObsPtr> accum_obs;
    std::vector<EphemBasePtr> accum_ephems;
    for (uint32_t i = 0; i < gnss_meas_buf.size(); ++i)
    {
        std::copy(gnss_meas_buf[i].begin(), gnss_meas_buf[i].end(), std::back_inserter(accum_obs));
        std::copy(gnss_ephem_buf[i].begin(), gnss_ephem_buf[i].end(), std::back_inserter(accum_ephems));
    }
    Eigen::Matrix<double, 7, 1> xyzt = Psr_pos(accum_obs, accum_ephems, iono_params);
    // cout << "check 68:" << iono_params[0] << ";" << iono_params[7] << ";" << satsys(accum_obs[0]->sat, NULL) << ";" << xyzt.transpose() << endl;
    if (xyzt.topLeftCorner<3, 1>().norm() == 0)
    {
        std::cerr << "Failed to obtain a rough reference location.\n";
        return false;
    }

    for (uint32_t k_ = 0; k_ < 4; ++k_)
    {
        if (fabs(xyzt(k_+3)) < 1)
            xyzt(k_+3) = 0;          // not observed yet
    }

    result = xyzt;
    return true;
}

bool GNSSLIInitializer::yaw_alignment(const std::vector<Eigen::Vector3d> &local_vs, 
    const Eigen::Vector3d &rough_anchor_ecef, double &aligned_yaw, double &rcv_ddt)
{
    aligned_yaw = 0;
    rcv_ddt = 0;

    double est_yaw = 0;
    double est_rcv_ddt = 0;

    Eigen::Matrix3d rough_R_ecef_enu = ecef2rotation(rough_anchor_ecef);
    uint32_t align_iter = 0;
    double align_dx_norm = 1.0;
    while (align_iter < MAX_ITERATION && align_dx_norm > CONVERGENCE_EPSILON)
    {
        Eigen::MatrixXd align_G(num_all_meas, 2);
        align_G.setZero();
        align_G.col(1).setOnes();
        Eigen::VectorXd align_b(num_all_meas);
        align_b.setZero();
        Eigen::Matrix3d align_R_enu_local(Eigen::AngleAxisd(est_yaw, Eigen::Vector3d::UnitZ()));
        Eigen::Matrix3d align_tmp_M;
        align_tmp_M << -sin(est_yaw), -cos(est_yaw), 0,
                        cos(est_yaw), -sin(est_yaw), 0,
                        0       , 0        , 0;
        
        uint32_t align_counter = 0;
        for (uint32_t i = 0; i < gnss_meas_buf.size(); ++i)
        {
            Eigen::Matrix<double, 4, 1> ecef_vel_ddt;
            ecef_vel_ddt.head<3>() = rough_R_ecef_enu * align_R_enu_local * local_vs[i];
            ecef_vel_ddt(3) = est_rcv_ddt;
            Eigen::VectorXd epoch_res;
            Eigen::MatrixXd epoch_J;
            dopp_res(ecef_vel_ddt, rough_anchor_ecef, gnss_meas_buf[i], all_sat_states[i], epoch_res, epoch_J);
            align_b.segment(align_counter, gnss_meas_buf[i].size()) = epoch_res;
            align_G.block(align_counter, 0, gnss_meas_buf[i].size(), 1) = 
                epoch_J.leftCols(3)*rough_R_ecef_enu*align_tmp_M*local_vs[i];
            align_counter += gnss_meas_buf[i].size();
        }
        Eigen::VectorXd dx = -(align_G.transpose()*align_G).inverse() * align_G.transpose() * align_b;
        est_yaw += dx(0);
        est_rcv_ddt += dx(1);
        align_dx_norm = dx.norm();
        ++ align_iter;
    }

    if (align_iter > MAX_ITERATION)
    {
        std::cerr << "Fail to initialize yaw offset.\n";
        return false;
    }

    aligned_yaw = est_yaw;
    if (aligned_yaw > M_PI)
        aligned_yaw -= floor(est_yaw/(2.0*M_PI) + 0.5) * (2.0*M_PI);
    else if (aligned_yaw < -M_PI)
        aligned_yaw -=  ceil(est_yaw/(2.0*M_PI) - 0.5) * (2.0*M_PI);

    rcv_ddt = est_rcv_ddt;

    return true;
}

bool GNSSLIInitializer::anchor_refinement(const std::vector<Eigen::Vector3d> &local_ps, 
    const double aligned_yaw, const double aligned_ddt, 
    const Eigen::Matrix<double, 7, 1> &rough_ecef_dt, Eigen::Matrix<double, 7, 1> &refined_ecef_dt)
{
    refined_ecef_dt.setZero();

    Eigen::Matrix3d aligned_R_enu_local(Eigen::AngleAxisd(aligned_yaw, Eigen::Vector3d::UnitZ()));

    // refine anchor point and receiver clock bias
    Eigen::Vector3d refine_anchor = rough_ecef_dt.head<3>();
    Eigen::Vector4d refine_dt = rough_ecef_dt.tail<4>();
    uint32_t refine_iter = 0;
    double refine_dx_norm = 1.0;
    // Eigen::Vector3d refine_pos;
    // refine_pos.setZero();
    // for (uint32_t k = 0; k < local_ps.size(); k++)
    // {
    //     refine_pos += local_ps[k];
    // }
    // refine_pos /= local_ps.size();
    std::vector<uint32_t> unobserved_sys;
    for (uint32_t k_ = 0; k_ < 4; ++k_)
    {
        if (rough_ecef_dt(3+k_) == 0)
            unobserved_sys.push_back(k_);
    }

    while (refine_iter < MAX_ITERATION && refine_dx_norm > CONVERGENCE_EPSILON)
    {
        Eigen::MatrixXd refine_G(num_all_meas+unobserved_sys.size(), 7);
        Eigen::VectorXd refine_b(num_all_meas+unobserved_sys.size());
        refine_G.setZero();
        refine_b.setZero();
        uint32_t refine_counter = 0;
        Eigen::Matrix3d refine_R_ecef_enu = ecef2rotation(refine_anchor);
        Eigen::Matrix3d refine_R_ecef_local = refine_R_ecef_enu * aligned_R_enu_local;

        for (uint32_t i = 0; i < gnss_meas_buf.size(); ++i)
        {
            Eigen::Matrix<double, 7, 1> ecef_xyz_dt;
            ecef_xyz_dt.head<3>() = refine_R_ecef_local * (local_ps[i] - local_ps[0]) + refine_anchor;
            ecef_xyz_dt.tail<4>() = refine_dt + aligned_ddt * Eigen::Vector4d::Ones() * (time2sec(gnss_meas_buf[i][0]->time) - time2sec(gnss_meas_buf[0][0]->time)); // ? must be wrong !

            Eigen::VectorXd epoch_res;
            Eigen::MatrixXd epoch_J;
            std::vector<Eigen::Vector2d> tmp_atmos_delay, tmp_sv_azel;
            psr_res(ecef_xyz_dt, gnss_meas_buf[i], all_sat_states[i], iono_params, 
                epoch_res, epoch_J, tmp_atmos_delay, tmp_sv_azel);
            refine_b.segment(refine_counter, gnss_meas_buf[i].size()) = epoch_res;
            refine_G.middleRows(refine_counter, gnss_meas_buf[i].size()) = epoch_J;
            refine_counter += gnss_meas_buf[i].size();
        }
        for (uint32_t k : unobserved_sys)
        {
            refine_b(refine_counter) = 0;
            refine_G(refine_counter, k+3) = 1.0;
            ++ refine_counter;
        }

        Eigen::VectorXd dx = -(refine_G.transpose()*refine_G).inverse() * refine_G.transpose() * refine_b;
        refine_anchor += dx.head<3>();
        refine_dt += dx.tail<4>();
        refine_dx_norm = dx.norm();
        ++ refine_iter;
    }

    if (refine_iter > MAX_ITERATION)
    {
        std::cerr << "Fail to perform anchor refinement.\n";
        return false;
    }

    refined_ecef_dt.head<3>() = refine_anchor;
    refined_ecef_dt.tail<4>() = refine_dt;

    return true;
}

bool GNSSLIInitializer::yaw_refinement(const std::vector<Eigen::Vector3d> &local_vs, const Eigen::Vector3d &refined_anchor_ecef,
    const std::vector<Eigen::Vector3d> &local_ps, double &aligned_yaw, double &rcv_ddt)
{
    aligned_yaw = 0;
    rcv_ddt = 0;

    double est_yaw = 0;
    double est_rcv_ddt = 0;

    Eigen::Matrix3d refined_R_ecef_enu = ecef2rotation(refined_anchor_ecef);
    uint32_t align_iter = 0;
    double align_dx_norm = 1.0;
    while (align_iter < MAX_ITERATION && align_dx_norm > CONVERGENCE_EPSILON)
    {
        Eigen::MatrixXd align_G(num_all_meas, 2);
        align_G.setZero();
        align_G.col(1).setOnes();
        Eigen::VectorXd align_b(num_all_meas);
        align_b.setZero();
        Eigen::Matrix3d align_R_enu_local(Eigen::AngleAxisd(est_yaw, Eigen::Vector3d::UnitZ()));
        Eigen::Matrix3d align_tmp_M;
        align_tmp_M << -sin(est_yaw), -cos(est_yaw), 0,
                        cos(est_yaw), -sin(est_yaw), 0,
                        0       , 0        , 0;
        
        uint32_t align_counter = 0;
        for (uint32_t i = 0; i < gnss_meas_buf.size(); ++i)
        {
            Eigen::Matrix<double, 4, 1> ecef_vel_ddt;
            ecef_vel_ddt.head<3>() = refined_R_ecef_enu * align_R_enu_local * local_vs[i];
            ecef_vel_ddt(3) = est_rcv_ddt;
            Eigen::VectorXd epoch_res;
            Eigen::MatrixXd epoch_J;
            Eigen::Vector3d ecef_pos = refined_R_ecef_enu * align_R_enu_local * (local_ps[i] - local_ps[0]) + refined_anchor_ecef;
            dopp_res(ecef_vel_ddt, ecef_pos, gnss_meas_buf[i], all_sat_states[i], epoch_res, epoch_J);
            align_b.segment(align_counter, gnss_meas_buf[i].size()) = epoch_res;
            align_G.block(align_counter, 0, gnss_meas_buf[i].size(), 1) = 
                epoch_J.leftCols(3)*refined_R_ecef_enu*align_tmp_M*local_vs[i];
            align_counter += gnss_meas_buf[i].size();
        }
        Eigen::VectorXd dx = -(align_G.transpose()*align_G).inverse() * align_G.transpose() * align_b;
        est_yaw += dx(0);
        est_rcv_ddt += dx(1);
        align_dx_norm = dx.norm();
        ++ align_iter;
    }

    if (align_iter > MAX_ITERATION)
    {
        std::cerr << "Fail to initialize yaw offset.\n";
        return false;
    }

    aligned_yaw = est_yaw;
    if (aligned_yaw > M_PI)
        aligned_yaw -= floor(est_yaw/(2.0*M_PI) + 0.5) * (2.0*M_PI);
    else if (aligned_yaw < -M_PI)
        aligned_yaw -=  ceil(est_yaw/(2.0*M_PI) - 0.5) * (2.0*M_PI);

    rcv_ddt = est_rcv_ddt;

    return true;
}

bool GNSSLIInitializer::robust_alignment(
    const std::vector<Eigen::Vector3d> &local_ps,
    const std::vector<Eigen::Vector3d> &local_vs,
    const RobustAlignmentOptions &options,
    RobustAlignmentResult &result)
{
    const size_t epoch_count = gnss_meas_buf.size();
    if (epoch_count < 2 || local_ps.size() != epoch_count ||
        local_vs.size() != epoch_count)
        return false;

    std::vector<size_t> valid_epochs;
    std::vector<Eigen::Matrix<double, 7, 1>> spp_solutions;
    valid_epochs.reserve(epoch_count);
    spp_solutions.reserve(epoch_count);
    for (size_t epoch = 0; epoch < epoch_count; ++epoch)
    {
        const Eigen::Matrix<double, 7, 1> spp =
            Psr_pos(gnss_meas_buf[epoch], gnss_ephem_buf[epoch], iono_params);
        if (spp.head<3>().allFinite() && spp.head<3>().norm() > 1.0)
        {
            valid_epochs.push_back(epoch);
            spp_solutions.push_back(spp);
        }
    }
    if (static_cast<int>(valid_epochs.size()) < options.min_valid_spp_epochs)
        return false;

    // Obtain a data-driven initial yaw by aligning horizontal trajectory
    // increments. Translation cancels, so the initialization is insensitive
    // to the arbitrary origin of the LIO map.
    Eigen::Vector3d spp_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d local_mean = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < valid_epochs.size(); ++i)
    {
        spp_mean += spp_solutions[i].head<3>();
        local_mean += local_ps[valid_epochs[i]];
    }
    spp_mean /= static_cast<double>(valid_epochs.size());
    local_mean /= static_cast<double>(valid_epochs.size());
    const Eigen::Matrix3d ecef_from_enu = ecef2rotation(spp_mean);
    double cross_sum = 0.0, dot_sum = 0.0;
    for (size_t i = 0; i < valid_epochs.size(); ++i)
    {
        const Eigen::Vector2d local =
            (local_ps[valid_epochs[i]] - local_mean).head<2>();
        const Eigen::Vector2d enu =
            (ecef_from_enu.transpose() *
             (spp_solutions[i].head<3>() - spp_mean)).head<2>();
        cross_sum += local.x() * enu.y() - local.y() * enu.x();
        dot_sum += local.dot(enu);
    }
    if (std::hypot(cross_sum, dot_sum) < 1e-3)
        return false;

    // State: ECEF anchor (3), full local-to-ENU rotation vector (3),
    // receiver clock drift (1). No nonholonomic constraint is used.
    Eigen::Matrix<double, 7, 1> state;
    state.setZero();
    state(5) = std::atan2(cross_sum, dot_sum);
    const auto rotation_from_vector = [](const Eigen::Vector3d &vector) {
        const double angle = vector.norm();
        return angle < 1e-12
                   ? Eigen::Matrix3d::Identity()
                   : Eigen::AngleAxisd(angle, vector / angle).toRotationMatrix();
    };
    state.head<3>() = spp_mean -
                      ecef_from_enu *
                          rotation_from_vector(state.segment<3>(3)) * local_mean;

    const double pseudorange_sigma =
        std::max(0.1, options.pseudorange_sigma_m);
    const double doppler_sigma = std::max(0.05, options.doppler_sigma_mps);
    const double huber_k = std::max(0.1, options.huber_k);
    const auto huber_weight = [huber_k](double normalized_residual) {
        const double magnitude = std::abs(normalized_residual);
        return magnitude <= huber_k ? 1.0 : huber_k / magnitude;
    };

    int doppler_count = 0;
    for (int iteration = 0; iteration < std::max(1, options.max_iterations);
         ++iteration)
    {
        Eigen::Matrix<double, 7, 7> normal =
            Eigen::Matrix<double, 7, 7>::Zero();
        Eigen::Matrix<double, 7, 1> rhs =
            Eigen::Matrix<double, 7, 1>::Zero();
        std::vector<Eigen::Vector4d> clock_normal(
            valid_epochs.size(), Eigen::Vector4d::Zero());
        std::vector<Eigen::Vector4d> clock_rhs(
            valid_epochs.size(), Eigen::Vector4d::Zero());
        doppler_count = 0;

        const Eigen::Matrix3d rotation =
            ecef_from_enu * rotation_from_vector(state.segment<3>(3));

        // SPP is used only for the initial anchor and clock-bias seeds. The
        // optimized position is constrained by every raw pseudorange residual.
        for (size_t i = 0; i < valid_epochs.size(); ++i)
        {
            const size_t epoch = valid_epochs[i];
            Eigen::Matrix<double, 7, 1> receiver_state = spp_solutions[i];
            receiver_state.head<3>() =
                state.head<3>() + rotation * local_ps[epoch];
            Eigen::VectorXd residual;
            Eigen::MatrixXd raw_jacobian;
            std::vector<Eigen::Vector2d> atmosphere, azimuth_elevation;
            psr_res(receiver_state, gnss_meas_buf[epoch],
                    all_sat_states[epoch], iono_params, residual, raw_jacobian,
                    atmosphere, azimuth_elevation);
            for (int row = 0; row < residual.rows(); ++row)
            {
                if (raw_jacobian.cols() < 3 ||
                    raw_jacobian.row(row).head<3>().norm() <= 0.0 ||
                    !std::isfinite(residual(row)))
                    continue;
                Eigen::Matrix<double, 1, 7> jacobian =
                    Eigen::Matrix<double, 1, 7>::Zero();
                jacobian.head<3>() = raw_jacobian.row(row).head<3>();
                for (int axis = 0; axis < 3; ++axis)
                {
                    const double epsilon = 1e-6;
                    Eigen::Vector3d plus = state.segment<3>(3);
                    Eigen::Vector3d minus = plus;
                    plus(axis) += epsilon;
                    minus(axis) -= epsilon;
                    const Eigen::Vector3d position_derivative =
                        ecef_from_enu *
                        (rotation_from_vector(plus) -
                         rotation_from_vector(minus)) * local_ps[epoch] /
                        (2.0 * epsilon);
                    jacobian(3 + axis) =
                        raw_jacobian.row(row).head<3>().dot(
                            position_derivative);
                }
                const double normalized = residual(row) / pseudorange_sigma;
                const double weight = huber_weight(normalized) /
                                      (pseudorange_sigma * pseudorange_sigma);
                normal.noalias() += weight * jacobian.transpose() * jacobian;
                rhs.noalias() += weight * jacobian.transpose() * residual(row);
                if (raw_jacobian.cols() >= 7)
                {
                    for (int system = 0; system < 4; ++system)
                    {
                        const double clock_jacobian =
                            raw_jacobian(row, 3 + system);
                        clock_normal[i](system) +=
                            weight * clock_jacobian * clock_jacobian;
                        clock_rhs[i](system) +=
                            weight * clock_jacobian * residual(row);
                    }
                }
            }
        }

        const auto doppler_residual = [&](size_t epoch, size_t observation,
                                          const Eigen::Matrix<double, 7, 1> &x) {
            const Eigen::Matrix3d current_rotation =
                ecef_from_enu * rotation_from_vector(x.segment<3>(3));
            const Eigen::Vector3d receiver_position =
                x.head<3>() + current_rotation * local_ps[epoch];
            Eigen::Matrix<double, 4, 1> receiver_velocity_clock;
            receiver_velocity_clock << current_rotation * local_vs[epoch], x(6);
            Eigen::VectorXd residual;
            Eigen::MatrixXd unused_jacobian;
            dopp_res(receiver_velocity_clock, receiver_position,
                     {gnss_meas_buf[epoch][observation]},
                     {all_sat_states[epoch][observation]}, residual,
                     unused_jacobian);
            return residual.size() == 1 && std::isfinite(residual(0))
                       ? residual(0)
                       : std::numeric_limits<double>::quiet_NaN();
        };

        for (size_t epoch = 0; epoch < epoch_count; ++epoch)
        {
            for (size_t observation = 0;
                 observation < gnss_meas_buf[epoch].size(); ++observation)
            {
                int frequency_index = -1;
                if (L1_freq(gnss_meas_buf[epoch][observation],
                            &frequency_index) <= 0.0 || frequency_index < 0 ||
                    static_cast<size_t>(frequency_index) >=
                        gnss_meas_buf[epoch][observation]->dopp.size() ||
                    !std::isfinite(
                        gnss_meas_buf[epoch][observation]->dopp[frequency_index]))
                    continue;
                const double residual =
                    doppler_residual(epoch, observation, state);
                if (!std::isfinite(residual)) continue;
                Eigen::Matrix<double, 1, 7> jacobian;
                for (int column = 0; column < 7; ++column)
                {
                    const double epsilon = column < 3 ? 0.01 : 1e-5;
                    Eigen::Matrix<double, 7, 1> plus = state, minus = state;
                    plus(column) += epsilon;
                    minus(column) -= epsilon;
                    jacobian(column) =
                        (doppler_residual(epoch, observation, plus) -
                         doppler_residual(epoch, observation, minus)) /
                        (2.0 * epsilon);
                }
                if (!jacobian.allFinite()) continue;
                const double normalized = residual / doppler_sigma;
                const double weight = huber_weight(normalized) /
                                      (doppler_sigma * doppler_sigma);
                normal.noalias() += weight * jacobian.transpose() * jacobian;
                rhs.noalias() += weight * jacobian.transpose() * residual;
                ++doppler_count;
            }
        }
        if (doppler_count < 4) return false;
        normal.diagonal().array() += 1e-6;
        const Eigen::Matrix<double, 7, 1> delta = -normal.ldlt().solve(rhs);
        if (!delta.allFinite()) return false;
        state += delta;
        for (size_t i = 0; i < spp_solutions.size(); ++i)
        {
            for (int system = 0; system < 4; ++system)
            {
                if (clock_normal[i](system) > 1e-12)
                    spp_solutions[i](3 + system) -=
                        clock_rhs[i](system) / clock_normal[i](system);
            }
        }
        if (delta.head<3>().norm() < 1e-3 &&
            delta.segment<3>(3).norm() < 1e-7 && std::abs(delta(6)) < 1e-3)
            break;
    }

    result.anchor_ecef = state.head<3>();
    const Eigen::Matrix3d local_from_enu =
        rotation_from_vector(state.segment<3>(3));
    result.rotation_ecef_local = ecef_from_enu * local_from_enu;
    result.roll_rad = std::atan2(local_from_enu(2, 1), local_from_enu(2, 2));
    result.pitch_rad = std::asin(std::max(-1.0, std::min(1.0,
                                      -local_from_enu(2, 0))));
    result.yaw_rad = std::atan2(local_from_enu(1, 0), local_from_enu(0, 0));
    result.receiver_clock_drift_mps = state(6);
    result.valid_spp_epochs = static_cast<int>(valid_epochs.size());
    result.doppler_factors = doppler_count;
    return result.anchor_ecef.allFinite() && std::isfinite(result.yaw_rad) &&
           std::isfinite(result.receiver_clock_drift_mps);
}

bool GNSSLIInitializer::factor_graph_alignment(
    const std::vector<Eigen::Vector3d> &local_imu_positions,
    const std::vector<Eigen::Vector3d> &local_imu_velocities,
    const std::vector<Eigen::Matrix3d> &local_attitudes,
    const std::vector<Eigen::Vector3d> &local_angular_velocities,
    const Eigen::Vector3d &lever_arm,
    const Eigen::Matrix<double, 7, 1> &coarse_solution,
    const BaseStationData *base_station_data,
    const RobustAlignmentOptions &options,
    RobustAlignmentResult &result)
{
    const size_t count = gnss_meas_buf.size();
    if (count < 2 || local_imu_positions.size() != count ||
        local_imu_velocities.size() != count || local_attitudes.size() != count ||
        local_angular_velocities.size() != count ||
        !coarse_solution.head<3>().allFinite())
        return false;

    const auto key_r = [](size_t k) { return gtsam::Symbol('r', k); };
    const auto key_a = [](size_t k) { return gtsam::Symbol('a', k); };
    const auto key_b = [](size_t k) { return gtsam::Symbol('b', k); };
    const auto key_c = [](size_t k) { return gtsam::Symbol('c', k); };
    const auto key_n = [](size_t k) { return gtsam::Symbol('n', k); };
    const gtsam::Key key_e = gtsam::Symbol('e', 0);
    const gtsam::Key key_p = gtsam::Symbol('p', 0);

    double initial_yaw = 0.0, initial_drift = 0.0;
    yaw_alignment(local_imu_velocities, coarse_solution.head<3>(),
                  initial_yaw, initial_drift);
    const Eigen::Matrix3d ecef_from_enu =
        ecef2rotation(coarse_solution.head<3>());
    const Eigen::Matrix3d initial_global_rotation =
        ecef_from_enu *
        Eigen::AngleAxisd(initial_yaw, Eigen::Vector3d::UnitZ())
            .toRotationMatrix();
    Eigen::Vector3d local_antenna_center = Eigen::Vector3d::Zero();
    for (size_t epoch = 0; epoch < count; ++epoch)
        local_antenna_center += local_imu_positions[epoch] +
                                local_attitudes[epoch] * lever_arm;
    local_antenna_center /= static_cast<double>(count);

    gtsam::NonlinearFactorGraph graph;
    gtsam::Values values;
    values.insert(key_e, gtsam::Vector3(coarse_solution.head<3>()));
    values.insert(key_p, gtsam::Rot3(initial_global_rotation));

    const double deg = M_PI / 180.0;
    const auto anchor_noise = gtsam::noiseModel::Isotropic::Sigma(
        3, std::max(0.05, options.anchor_prior_sigma_m));
    const auto global_rotation_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector3() <<
             std::max(0.01, options.first_roll_pitch_sigma_deg) * deg,
             std::max(0.01, options.first_roll_pitch_sigma_deg) * deg,
             std::max(1.0, options.first_yaw_sigma_deg) * deg).finished());
    graph.add(gtsam::PriorFactor<gtsam::Vector3>(
        key_e, coarse_solution.head<3>(), anchor_noise));
    graph.add(gtsam::PriorFactor<gtsam::Rot3>(
        key_p, gtsam::Rot3(initial_global_rotation), global_rotation_noise));

    const auto nav_prior = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() <<
             Eigen::Vector3d::Constant(
                 std::max(0.01, options.lio_position_sigma_m)),
             Eigen::Vector3d::Constant(
                 std::max(0.01, options.lio_velocity_sigma_mps))).finished());
    const auto nav_between = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() <<
             Eigen::Vector3d::Constant(
                 std::max(0.01, options.lio_position_sigma_m)),
             Eigen::Vector3d::Constant(
                 std::max(0.01, options.lio_velocity_sigma_mps))).finished());
    const auto attitude_noise = gtsam::noiseModel::Isotropic::Sigma(
        3, std::max(0.01, options.lio_attitude_sigma_deg) * deg);
    const auto attitude_between = gtsam::noiseModel::Isotropic::Sigma(
        3, std::max(0.01, options.lio_attitude_sigma_deg) * deg);
    const auto first_attitude_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector3() <<
             std::max(0.01, options.first_roll_pitch_sigma_deg) * deg,
             std::max(0.01, options.first_roll_pitch_sigma_deg) * deg,
             std::max(1.0, options.first_yaw_sigma_deg) * deg).finished());
    const auto clock_prior =
        gtsam::noiseModel::Isotropic::Sigma(4, 100.0);
    const auto clock_dynamics_noise =
        gtsam::noiseModel::Isotropic::Sigma(4, 2.0);
    const auto drift_prior =
        gtsam::noiseModel::Isotropic::Sigma(1, 20.0);
    const auto drift_between =
        gtsam::noiseModel::Isotropic::Sigma(1, 0.5);
    const auto raw_noise = gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::Huber::Create(
            std::max(0.1, options.huber_k)),
        gtsam::noiseModel::Isotropic::Sigma(2, 1.0));

    // Initialization ambiguities are float values in metres.  An ambiguity is
    // shared only over one continuous rover/base/ref satellite arc; otherwise
    // a per-epoch ambiguity would absorb the whole carrier observation and add
    // no geometric information to the ECEF anchor.
    using DdArcId = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;
    std::map<uint32_t, uint32_t> arc_generation;
    std::map<uint32_t, double> last_carrier_epoch;
    std::map<DdArcId, gtsam::Key> ambiguity_keys;
    size_t next_ambiguity = 0;

    std::vector<Eigen::Vector4d> clock_seeds(count,
                                             coarse_solution.tail<4>());
    for (size_t epoch = 0; epoch < count; ++epoch)
    {
        const Eigen::Matrix<double, 7, 1> spp =
            Psr_pos(gnss_meas_buf[epoch], gnss_ephem_buf[epoch], iono_params);
        if (spp.head<3>().norm() > 1.0 && spp.allFinite())
            clock_seeds[epoch] = spp.tail<4>();

        gtsam::Vector6 nav;
        nav << local_imu_positions[epoch], local_imu_velocities[epoch];
        values.insert(key_r(epoch), gtsam::Rot3(local_attitudes[epoch]));
        values.insert(key_a(epoch), nav);
        values.insert(key_b(epoch), gtsam::Vector4(clock_seeds[epoch]));
        values.insert(key_c(epoch), gtsam::Vector1(initial_drift));
        graph.add(gtsam::PriorFactor<gtsam::Vector6>(key_a(epoch), nav,
                                                     nav_prior));
        graph.add(gtsam::PriorFactor<gtsam::Vector4>(
            key_b(epoch), clock_seeds[epoch], clock_prior));
        graph.add(gtsam::PriorFactor<gtsam::Vector1>(
            key_c(epoch), gtsam::Vector1(initial_drift), drift_prior));
        if (epoch == 0)
            graph.add(gtsam::PriorFactor<gtsam::Rot3>(
                key_r(epoch), gtsam::Rot3(local_attitudes[epoch]),
                first_attitude_noise));
        else
        {
            graph.add(gtsam::PriorFactor<gtsam::Rot3>(
                key_r(epoch), gtsam::Rot3(local_attitudes[epoch]),
                attitude_noise));
            gtsam::Vector6 relative_nav;
            relative_nav <<
                local_imu_positions[epoch] - local_imu_positions[epoch - 1],
                local_imu_velocities[epoch] - local_imu_velocities[epoch - 1];
            graph.add(gtsam::BetweenFactor<gtsam::Vector6>(
                key_a(epoch - 1), key_a(epoch), relative_nav, nav_between));
            graph.add(gtsam::BetweenFactor<gtsam::Rot3>(
                key_r(epoch - 1), key_r(epoch),
                gtsam::Rot3(local_attitudes[epoch - 1]).between(
                    gtsam::Rot3(local_attitudes[epoch])), attitude_between));
            const double delta_t =
                time2sec(gnss_meas_buf[epoch][0]->time) -
                time2sec(gnss_meas_buf[epoch - 1][0]->time);
            bool observed_systems[4] = {true, true, true, true};
            graph.emplace_shared<ligo::DtDdtFactor>(
                key_b(epoch - 1), key_b(epoch), key_c(epoch - 1),
                key_c(epoch), observed_systems, delta_t,
                clock_dynamics_noise);
            graph.emplace_shared<ligo::DdtSmoothFactor>(
                key_c(epoch - 1), key_c(epoch), drift_between);
        }

        for (size_t observation = 0;
             observation < gnss_meas_buf[epoch].size(); ++observation)
        {
            const ObsPtr &obs = gnss_meas_buf[epoch][observation];
            int frequency_index = -1;
            const double frequency = L1_freq(obs, &frequency_index);
            if (frequency <= 0.0 || frequency_index < 0 ||
                static_cast<size_t>(frequency_index) >= obs->psr.size() ||
                static_cast<size_t>(frequency_index) >= obs->dopp.size() ||
                !std::isfinite(obs->psr[frequency_index]) ||
                !std::isfinite(obs->dopp[frequency_index]))
                continue;
            const SatStatePtr &satellite = all_sat_states[epoch][observation];
            const uint32_t system = satsys(obs->sat, nullptr);
            const auto system_it = sys2idx.find(system);
            if (!satellite || system_it == sys2idx.end()) continue;
            const double psr_std =
                static_cast<size_t>(frequency_index) < obs->psr_std.size()
                    ? std::max(0.16, obs->psr_std[frequency_index]) : 1.0;
            const double dopp_std =
                static_cast<size_t>(frequency_index) < obs->dopp_std.size()
                    ? std::max(0.256, obs->dopp_std[frequency_index]) : 1.0;
            double factor_values[30] = {0.0};
            factor_values[0] = lever_arm.x();
            factor_values[1] = lever_arm.y();
            factor_values[2] = lever_arm.z();
            factor_values[3] = local_antenna_center.x();
            factor_values[4] = local_antenna_center.y();
            factor_values[5] = local_antenna_center.z();
            factor_values[6] = satellite->pos.x();
            factor_values[7] = satellite->pos.y();
            factor_values[8] = satellite->pos.z();
            factor_values[9] = satellite->vel.x();
            factor_values[10] = satellite->vel.y();
            factor_values[11] = satellite->vel.z();
            factor_values[12] = satellite->dt;
            factor_values[13] = satellite->tgd;
            factor_values[14] = satellite->ddt;
            // Preserve receiver-reported uncertainty while applying the YAML
            // values as noise floors/scales for initialization.
            factor_values[15] =
                std::max(psr_std, options.pseudorange_sigma_m) / 0.16;
            factor_values[16] =
                (dopp_std / 0.256) *
                (std::max(0.05, options.doppler_sigma_mps) / 0.5);
            factor_values[17] = 1.0;
            for (int i = 0; i < 8; ++i)
                factor_values[18 + i] =
                    static_cast<size_t>(i) < iono_params.size()
                        ? iono_params[i] : 0.0;
            factor_values[26] = time2sec(obs->time);
            factor_values[27] = frequency;
            factor_values[28] = obs->psr[frequency_index];
            factor_values[29] = obs->dopp[frequency_index];
            graph.emplace_shared<ligo::GnssPsrDoppFactor>(
                key_r(epoch), key_a(epoch), key_b(epoch), key_c(epoch), key_e,
                key_p, false, factor_values, system_it->second,
                local_angular_velocities[epoch].cross(lever_arm), raw_noise);
            ++result.doppler_factors;
        }

        if (options.use_dd_carrier_phase && base_station_data &&
            !base_station_data->empty() && !gnss_meas_buf[epoch].empty())
        {
            const double timestamp = time2sec(gnss_meas_buf[epoch][0]->time);
            const auto *base_epoch = base_station_data->epoch(
                timestamp, options.base_epoch_tolerance_s, nullptr);
            if (base_epoch)
            {
                struct Candidate {
                    uint32_t sat = 0, system = 0;
                    Eigen::Vector3d sat_ecef = Eigen::Vector3d::Zero();
                    double sd_phase_m = 0.0, variance_m2 = 0.0;
                };
                std::vector<Candidate> candidates;
                for (size_t oi = 0; oi < gnss_meas_buf[epoch].size(); ++oi)
                {
                    const ObsPtr &obs = gnss_meas_buf[epoch][oi];
                    if (!obs || oi >= all_sat_states[epoch].size() ||
                        !all_sat_states[epoch][oi]) continue;
                    int fi = -1;
                    const double frequency = L1_freq(obs, &fi);
                    if (fi < 0 || frequency <= 0.0 ||
                        static_cast<size_t>(fi) >= obs->cp.size() ||
                        static_cast<size_t>(fi) >= obs->cp_std.size() ||
                        obs->cp[fi] == 0.0) continue;
                    const BaseCarrierObservation *base = findMatchingBaseCarrier(
                        *base_epoch, obs->sat,
                        normalizeRtkFrequency(obs->sat, frequency));
                    if (!base || !std::isfinite(base->carrier_cycles)) continue;
                    const uint8_t rover_lli = static_cast<size_t>(fi) < obs->LLI.size()
                        ? obs->LLI[fi] : 0U;
                    const bool bad_half_cycle = rtkHalfCycleInvalid(rover_lli) ||
                        rtkHalfCycleInvalid(base->loss_of_lock);
                    const bool explicit_slip = rtkCycleSlip(rover_lli) ||
                        rtkCycleSlip(base->loss_of_lock);
                    const auto previous = last_carrier_epoch.find(obs->sat);
                    const bool gap = previous != last_carrier_epoch.end() &&
                        !rtkArcIsContinuous(previous->second, timestamp,
                                            options.dd_gap_tolerance_s);
                    if (explicit_slip || gap) ++arc_generation[obs->sat];
                    last_carrier_epoch[obs->sat] = timestamp;
                    // Cycle-slip and half-cycle screening always precedes DD
                    // candidate construction and factor insertion.
                    if (explicit_slip || bad_half_cycle) continue;
                    const double wavelength = LIGHT_SPEED / frequency;
                    const double base_wavelength = LIGHT_SPEED / base->frequency_hz;
                    const double variance = rtkSingleDifferenceVarianceMeters2(
                        obs->cp_std[fi], wavelength, base->carrier_std_cycles,
                        base_wavelength);
                    if (!std::isfinite(variance)) continue;
                    candidates.push_back({obs->sat, satsys(obs->sat, nullptr),
                        all_sat_states[epoch][oi]->pos,
                        obs->cp[fi] * wavelength -
                            base->carrier_cycles * base_wavelength,
                        variance});
                }
                std::map<uint32_t, size_t> references;
                for (size_t i = 0; i < candidates.size(); ++i)
                {
                    const auto found = references.find(candidates[i].system);
                    if (found == references.end() ||
                        candidates[i].variance_m2 < candidates[found->second].variance_m2)
                        references[candidates[i].system] = i;
                }
                const Eigen::Vector3d antenna_offset =
                    local_attitudes[epoch] * lever_arm;
                // DoubleDiffCarrierFactor forms anchor + R*(p + offset).
                // The anchor represents the centered antenna trajectory, so
                // fold the same centre used by GnssPsrDoppFactor into offset.
                const Eigen::Vector3d centered_antenna_offset =
                    antenna_offset - local_antenna_center;
                const Eigen::Vector3d rover_seed = coarse_solution.head<3>() +
                    initial_global_rotation *
                    (local_imu_positions[epoch] + antenna_offset -
                     local_antenna_center);
                for (size_t i = 0; i < candidates.size(); ++i)
                {
                    const auto ref_it = references.find(candidates[i].system);
                    if (ref_it == references.end() || ref_it->second == i) continue;
                    const Candidate &sat = candidates[i];
                    const Candidate &ref = candidates[ref_it->second];
                    const uint32_t generation = std::max(
                        arc_generation[sat.sat], arc_generation[ref.sat]);
                    const DdArcId id(ref.sat, sat.sat, generation, sat.system);
                    auto ambiguity_it = ambiguity_keys.find(id);
                    const double measured = sat.sd_phase_m - ref.sd_phase_m;
                    const double geometry =
                        (sat.sat_ecef - rover_seed).norm() -
                        (sat.sat_ecef - base_station_data->ecefPosition()).norm() -
                        (ref.sat_ecef - rover_seed).norm() +
                        (ref.sat_ecef - base_station_data->ecefPosition()).norm();
                    if (ambiguity_it == ambiguity_keys.end())
                    {
                        const gtsam::Key ambiguity_key = key_n(next_ambiguity++);
                        ambiguity_it = ambiguity_keys.emplace(id, ambiguity_key).first;
                        values.insert(ambiguity_key, gtsam::Vector1(measured - geometry));
                        graph.add(gtsam::PriorFactor<gtsam::Vector1>(
                            ambiguity_key, gtsam::Vector1(measured - geometry),
                            gtsam::noiseModel::Isotropic::Sigma(
                                1, std::max(1.0, options.ambiguity_prior_sigma_m))));
                        ++result.float_ambiguities;
                    }
                    const double sigma = rtkDoubleDifferenceSigmaMeters(
                        sat.variance_m2, ref.variance_m2,
                        options.dd_sigma_floor_m);
                    if (!std::isfinite(sigma)) continue;
                    const auto dd_noise = gtsam::noiseModel::Robust::Create(
                        gtsam::noiseModel::mEstimator::Huber::Create(
                            std::max(0.1, options.huber_k)),
                        gtsam::noiseModel::Isotropic::Sigma(1, sigma));
                    graph.emplace_shared<ligo::DoubleDiffCarrierFactor>(
                        key_e, key_p, key_a(epoch), ambiguity_it->second,
                        centered_antenna_offset,
                        base_station_data->ecefPosition(),
                        sat.sat_ecef, ref.sat_ecef, measured, dd_noise);
                    ++result.dd_carrier_factors;
                }
            }
        }
    }
    if (result.doppler_factors < 4) return false;

    gtsam::LevenbergMarquardtParams parameters;
    parameters.maxIterations = std::max(1, options.max_iterations);
    parameters.setVerbosityLM("SILENT");
    const gtsam::Values estimate =
        gtsam::LevenbergMarquardtOptimizer(graph, values, parameters).optimize();
    result.rotation_ecef_local = estimate.at<gtsam::Rot3>(key_p).matrix();
    // key_e is the ECEF position of the centered antenna trajectory used by
    // GnssPsrDoppFactor.  The online graph, however, defines E(0) at the
    // uncentered local-frame origin. Convert the optimized quantity before it
    // leaves initialization; otherwise the full window-centre displacement is
    // added a second time (often appearing predominantly as a local-Z error).
    result.anchor_ecef = estimate.at<gtsam::Vector3>(key_e) -
                         result.rotation_ecef_local * local_antenna_center;
    result.final_attitude = estimate.at<gtsam::Rot3>(key_r(count - 1)).matrix();
    const gtsam::Vector6 final_nav =
        estimate.at<gtsam::Vector6>(key_a(count - 1));
    result.final_position = final_nav.head<3>();
    result.final_velocity = final_nav.tail<3>();
    result.receiver_clock_bias_m =
        estimate.at<gtsam::Vector4>(key_b(count - 1));
    result.receiver_clock_drift_mps =
        estimate.at<gtsam::Vector1>(key_c(count - 1))(0);
    const Eigen::Matrix3d local_from_enu =
        ecef_from_enu.transpose() * result.rotation_ecef_local;
    result.roll_rad = std::atan2(local_from_enu(2, 1), local_from_enu(2, 2));
    result.pitch_rad = std::asin(std::max(
        -1.0, std::min(1.0, -local_from_enu(2, 0))));
    result.yaw_rad = std::atan2(local_from_enu(1, 0), local_from_enu(0, 0));
    result.valid_spp_epochs = static_cast<int>(count);
    result.normalized_rms = std::sqrt(
        2.0 * graph.error(estimate) /
        std::max(1.0, 2.0 * static_cast<double>(result.doppler_factors) +
                          static_cast<double>(result.dd_carrier_factors)));
    try
    {
        const gtsam::Marginals marginals(graph, estimate);
        const gtsam::Matrix anchor_covariance =
            marginals.marginalCovariance(key_e);
        const gtsam::Matrix rotation_covariance =
            marginals.marginalCovariance(key_p);
        result.anchor_max_std_m =
            anchor_covariance.diagonal().cwiseMax(0.0).cwiseSqrt().maxCoeff();
        result.rotation_max_std_deg =
            rotation_covariance.diagonal().cwiseMax(0.0).cwiseSqrt().maxCoeff() /
            deg;
    }
    catch (const std::exception &)
    {
        return false;
    }
    return result.anchor_ecef.allFinite() &&
           result.rotation_ecef_local.allFinite() &&
           result.final_position.allFinite() && result.final_velocity.allFinite() &&
           result.anchor_max_std_m <= options.max_anchor_std_m &&
           result.rotation_max_std_deg <= options.max_rotation_std_deg &&
           result.normalized_rms <= options.max_normalized_rms;
}


  Eigen::Matrix<double, 7, 1> GNSSLIInitializer::Psr_pos(const std::vector<ObsPtr> &obs, 
        const std::vector<EphemBasePtr> &ephems, const std::vector<double> &iono_params)
    {
        Eigen::Matrix<double, 7, 1> result;
        result.setZero();

        std::vector<ObsPtr> valid_obs;
        std::vector<EphemBasePtr> valid_ephems;
        filter_L1(obs, ephems, valid_obs, valid_ephems);
        if (valid_obs.size() < 4)
        {
            LOG(ERROR) << "[gnss_comm::psr_pos] GNSS observation not enough.\n";
            return result;
        }

        std::vector<SatStatePtr> all_sat_states = sat_states(valid_obs, valid_ephems);
        Eigen::Matrix<double, 7, 1> xyzt;
        xyzt.setZero();
        double dx_norm = 1.0;
        uint32_t num_iter = 0;
        while(num_iter < MAX_ITER_PVT && dx_norm > EPSILON_PVT)
        {
            Eigen::VectorXd b;
            Eigen::MatrixXd G;
            std::vector<Eigen::Vector2d> atmos_delay;
            std::vector<Eigen::Vector2d> all_sv_azel;
            psr_res(xyzt, valid_obs, all_sat_states, iono_params, b, G, atmos_delay, all_sv_azel);
            std::vector<uint32_t> good_idx;
            // Eigen::VectorXd outlier = (G*xyzt + b).array().abs();
            // double mean_outlier = outlier.mean();
            for (uint32_t i = 0; i < valid_obs.size(); ++i)
            {
                // printf("outlier: %f,%f\n", outlier(i) - mean_outlier, outlier(i));
                // if (fabs(outlier(i) - mean_outlier) > 1000000) // 3.0*sqrt(G.row(i).norm()))
                // {continue;}
                // double check_num = G.row(i) * xyzt + b(i);
                // printf("check_num: %f\n", check_num);
                if (G.row(i).norm() <= 0)   continue;       // res not computed
                // if (all_sv_azel[i].y() > 15.0/180.0*M_PI)  
                    good_idx.push_back(i);
            }
            if (good_idx.size() < 4)
            {
                LOG(WARNING) << "[gnss_comm::psr_pos] too few good obs: " << good_idx.size();
                return result;
            }
            int sys_mask[4] = {0, 0, 0, 0};
            // for (uint32_t i = 0; i < valid_obs.size(); ++i)
            for (uint32_t i = 0; i < good_idx.size(); ++i)
            {
                const uint32_t obs_sys = satsys(valid_obs[good_idx[i]]->sat, NULL);
                sys_mask[sys2idx.at(obs_sys)] = 1;
            }
            uint32_t num_extra_constraint = 4;
            for (uint32_t k_ = 0; k_ < 4; ++k_)    num_extra_constraint -= sys_mask[k_];
            LOG_IF(FATAL, num_extra_constraint >= 4) << "[gnss_comm::psr_pos] too many extra-clock constraints.\n";

            const uint32_t good_num = good_idx.size();
            LOG_IF(ERROR, good_num < 4) << "too few good obs: " << good_num;

            Eigen::MatrixXd good_G(good_num+num_extra_constraint, 7);
            Eigen::VectorXd good_b(good_num+num_extra_constraint);
            Eigen::MatrixXd good_W(good_num+num_extra_constraint, good_num+num_extra_constraint);
            good_W.setZero();
            for (uint32_t i = 0; i < good_num; ++i)
            {
                const uint32_t origin_idx = good_idx[i];
                const ObsPtr &this_obs = valid_obs[origin_idx];
                good_G.row(i) = G.row(origin_idx);
                good_b(i) = b(origin_idx);
                // compose weight
                const double sin_el = sin(all_sv_azel[origin_idx].y());
                double weight = sin_el*sin_el; //*sin_el*sin_el;
                // cout << "weight:" << weight << endl;
                int l1_idx = -1;
                L1_freq(this_obs, &l1_idx);
                LOG_IF(FATAL, l1_idx < 0) << "[gnss_comm::psr_pos] no L1 observation found.\n";

                // if (this_obs->psr_std[l1_idx] > 0)
                    // weight /= (this_obs->psr_std[l1_idx]/0.16);
                // const uint32_t obs_sys = satsys(this_obs->sat, NULL);
                // if (obs_sys == SYS_GPS || obs_sys == SYS_BDS)
                //     weight /= valid_ephems[origin_idx]->ura-1;
                // else if (obs_sys == SYS_GAL)
                //     weight /= valid_ephems[origin_idx]->ura-2;
                // else if (obs_sys == SYS_GLO)
                //     weight /= 4;
                good_W(i, i) = weight;
            }
            uint32_t tmp_count = good_num;
            // add extra pseudo measurement to contraint unobservable clock bias
            for (size_t k_ = 0; k_ < 4; ++k_)
            {
                if (!sys_mask[k_])
                {
                    good_G.row(tmp_count).setZero();
                    good_G(tmp_count, k_+3) = 1.0;
                    good_b(tmp_count) = 0;
                    good_W(tmp_count, tmp_count) = 1000;       // large weight
                    ++tmp_count;
                }
            }

            // ready for solving
            Eigen::VectorXd dx = -(good_G.transpose()*good_W*good_G).inverse() * good_G.transpose() * good_W * good_b;
            if (dx_norm > 1e12)
            {
                xyzt.setZero();
                return xyzt;
            }
            dx_norm = dx.norm(); // / dx.cols();
            xyzt += dx;
            // LOG(INFO) << "cov is \n" << (G.transpose()*W*G).inverse();
            ++num_iter;
        }
        if (num_iter == MAX_ITER_PVT)
        {
            LOG(WARNING) << "[gnss_comm::psr_pos] XYZT solver reached maximum iterations.\n";
            return result;
        }

        result = xyzt;
        return result;
    }
