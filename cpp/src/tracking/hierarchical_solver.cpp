// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include "posetrak/tracking/hierarchical_solver.hpp"

#include <fmt/core.h>

#include "posetrak/core/skeleton_layout.hpp"
#include "posetrak/filters/rts_smoother.hpp"
#include "posetrak/tracking/relative_observations.hpp"
#include "posetrak/tracking/trajectory_stream.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace posetrak {

TrackerConfig build_stage_tracker_config(TrackerConfig const& parent_config,
                                         StageConfigOverrides const& overrides,
                                         SkeletonGroup const& group) {
    TrackerConfig child = parent_config;

    if (overrides.process_noise_std)
        child.process_noise_std = *overrides.process_noise_std;
    if (overrides.process_noise_vel_std)
        child.process_noise_vel_std = *overrides.process_noise_vel_std;
    if (overrides.velocity_half_life_s)
        child.velocity_half_life_s = *overrides.velocity_half_life_s;
    if (overrides.pose_noise_std)
        child.pose_noise_std = *overrides.pose_noise_std;
    if (overrides.calib_noise_std)
        child.calib_noise_std = *overrides.calib_noise_std;
    if (overrides.outlier_threshold)
        child.outlier_threshold = *overrides.outlier_threshold;
    if (overrides.init_joint_std)
        child.init_joint_std = *overrides.init_joint_std;
    if (overrides.init_velocity_std)
        child.init_velocity_std = *overrides.init_velocity_std;
    // min_inliers_ratio / max_innovation_norm: schema has them (tracker_config_stages),
    // but no TrackerConfig field exists yet to receive them -- not applied.

    child.active_joint_groups = {group.name};
    child.fixed_root_joint_name = group.freeflyer_joint;

    return child;
}

State expand_state_to_full_layout(State const& compact, SkeletonLayout const& compact_layout,
                                  SkeletonLayout const& full_layout) {
    State full(full_layout.total_storage_dof_count());
    full.set_root_position(compact.root_position());
    full.set_root_orientation(compact.root_orientation());
    full.set_root_velocity(compact.root_velocity());
    full.set_root_angular_velocity(compact.root_angular_velocity());

    Eigen::VectorXd angles = full.joint_angles();
    Eigen::VectorXd vels = full.joint_velocities();

    auto merge_map = full_layout.build_index_map_from(compact_layout);
    Eigen::VectorXd const& compact_angles = compact.joint_angles();
    Eigen::VectorXd const& compact_vels = compact.joint_velocities();
    for (size_t i = 0; i < merge_map.size(); ++i) {
        angles[merge_map[i]] = compact_angles[static_cast<Eigen::Index>(i)];
        vels[merge_map[i]] = compact_vels[static_cast<Eigen::Index>(i)];
    }
    full.set_joint_angles(angles);
    full.set_joint_velocities(vels);
    return full;
}

Eigen::VectorXd expand_cov_diag_to_full_layout(Eigen::VectorXd const& compact_diag,
                                               SkeletonLayout const& compact_layout,
                                               SkeletonLayout const& full_layout,
                                               double placeholder_pos_variance,
                                               double placeholder_vel_variance) {
    if (!compact_layout.has_floating_root() || !full_layout.has_floating_root()) {
        throw std::invalid_argument(
            "expand_cov_diag_to_full_layout: both layouts must have a floating root -- this "
            "expands a parent stage's own cov_diag, which always owns the skeleton's true root");
    }

    int const r = full_layout.root_error_dof_count();  // == compact_layout's, checked above
    int const k_full = full_layout.joint_active_dof_count();
    int const k_compact = compact_layout.joint_active_dof_count();
    Eigen::VectorXd full = Eigen::VectorXd::Zero(full_layout.error_state_dim());

    // Layout (see error_blob_index()'s doc comment):
    //   [root_pos_ori(r), joint_pos(K), root_vel_angvel(r), joint_vel(K)]
    int const full_root_vel_start = r + k_full;
    int const compact_root_vel_start = r + k_compact;

    // Root pose/velocity pass through unchanged.
    full.segment(0, r) = compact_diag.segment(0, r);
    full.segment(full_root_vel_start, r) = compact_diag.segment(compact_root_vel_start, r);

    // Joint blocks: placeholder everywhere, then overwrite with compact_layout's
    // own known variances at their correct full-layout error-state slots.
    full.segment(r, k_full).setConstant(placeholder_pos_variance);
    full.segment(full_root_vel_start + r, k_full).setConstant(placeholder_vel_variance);

    auto error_map = full_layout.build_error_index_map_from(compact_layout);
    for (size_t i = 0; i < error_map.size(); ++i) {
        int const full_error_idx = error_map[i];
        int const compact_error_idx = static_cast<int>(i);
        full[full_layout.error_blob_index(full_error_idx, /*is_velocity=*/false)] =
            compact_diag[compact_layout.error_blob_index(compact_error_idx, /*is_velocity=*/false)];
        full[full_layout.error_blob_index(full_error_idx, /*is_velocity=*/true)] =
            compact_diag[compact_layout.error_blob_index(compact_error_idx, /*is_velocity=*/true)];
    }
    return full;
}

namespace {

/// @brief Markers declared in both the parent's active group(s) and this
/// stage's own group -- the "parent-wins" set for patch_obs_results().
std::vector<std::string> compute_parent_owned_markers(Skeleton const& skeleton,
                                                      std::vector<std::string> const& parent_groups,
                                                      SkeletonGroup const& stage_group) {
    std::unordered_set<std::string> parent_markers;
    for (auto const& parent_group_name : parent_groups) {
        SkeletonGroup const* parent_group = skeleton.get_group(parent_group_name);
        if (parent_group == nullptr)
            continue;
        for (auto const& m : parent_group->markers)
            parent_markers.insert(m);
    }

    std::vector<std::string> shared;
    for (auto const& m : stage_group.markers) {
        if (parent_markers.count(m) > 0)
            shared.push_back(m);
    }
    return shared;
}

std::unordered_set<int> position_marker_ids(ObservationSet const& observations) {
    double const inf = std::numeric_limits<double>::infinity();
    std::unordered_set<int> ids;
    for (Observation const& obs : observations.get_all_in_range(-inf, inf)) {
        if (obs.mode == MeasurementMode::POSITION)
            ids.insert(obs.marker_id);
    }
    return ids;
}

/// @brief The markers the person's whole sequence observes. The loaded observations cover only
/// the tracked window, so the sequence is read again when a stage's ref_marker is not among
/// them: whether a stage substitutes it must not depend on the range tracked.
std::unordered_set<int>
sequence_marker_ids(PersonContext const& ctx,
                    std::vector<StageConfigOverrides> const& stage_overrides,
                    std::string const& db_path) {
    auto observed = position_marker_ids(ctx.observations);
    if (!std::isfinite(ctx.observation_window_start) && !std::isfinite(ctx.observation_window_end))
        return observed;

    auto const& markers = ctx.skeleton.markers();
    bool const missing = std::any_of(
        stage_overrides.begin(), stage_overrides.end(), [&](StageConfigOverrides const& stage) {
            SkeletonGroup const* group = ctx.skeleton.get_group(stage.group_name);
            if (group == nullptr)
                return false;
            for (int i = 0; i < static_cast<int>(markers.size()); ++i) {
                if (markers[i].name == group->ref_marker)
                    return observed.count(i) == 0;
            }
            return false;
        });
    if (!missing)
        return observed;

    auto const& tc = ctx.tracker_config;
    SessionReader reader(db_path);
    auto whole = reader.read_observations(
        {ctx.full_sequence_id, ctx.spec.person_id, {}, ObservationSource::Labelled},
        ctx.timing_job.get(), ctx.cameras_by_name, ctx.skeleton,
        {ctx.observation_min_confidence, tc.use_relative_observations, tc.relative_min_confidence,
         tc.pose_noise_std, tc.cross_pair_max_px, tc.cross_pair_max_n, tc.edited_kp_noise_std,
         tc.confidence_threshold_marker_names, tc.confidence_threshold_override,
         tc.hand_wrist_min_confidence, nullptr,
         tc.keypoint_noise_model ? &*tc.keypoint_noise_model : nullptr, tc.calib_noise_std});
    return position_marker_ids(whole.payload);
}

/// @brief Run one stage's forward pass + smoothing + DB merge. Returns why the stage failed:
/// no reference marker, or never_tracked_message().
std::optional<std::string> run_one_stage(PersonContext& parent_ctx,
                                         StageConfigOverrides const& overrides,
                                         std::vector<SmoothedFrame> const& parent_smoothed,
                                         std::unordered_set<int> const& observed_marker_ids,
                                         std::string const& db_path, bool verbose, bool quiet) {
    // A copy: the group takes the substitute reference marker if the stage needs one.
    Skeleton skeleton = parent_ctx.skeleton;
    SkeletonGroup const* group = skeleton.get_group(overrides.group_name);
    if (group == nullptr || group->freeflyer_joint.empty() || group->ref_marker.empty()) {
        throw std::runtime_error(fmt::format(
            "run_hierarchical_child_stages: group '{}' has no freeflyer_joint/ref_marker "
            "metadata (tracker_config_stages references it, but the skeleton's groups: "
            "section doesn't declare it as a child stage)",
            overrides.group_name));
    }

    if (!quiet) {
        fmt::print("\nHierarchical stage '{}': freeflyer={} ref_marker={}\n", group->name,
                   group->freeflyer_joint, group->ref_marker);
    }

    if (!parent_ctx.full_layout) {
        throw std::runtime_error(
            "run_hierarchical_child_stages: parent_ctx.full_layout is null -- "
            "build_person_context() should have built it whenever this person's tracker_config "
            "has hierarchical-solver stages");
    }
    SkeletonLayout const& parent_layout = *parent_ctx.full_layout;

    ResultWriter stage_writer(db_path, parent_ctx.result_writer->run_id(),
                              parent_ctx.spec.person_id);
    stage_writer.set_stage_status(group->name, "running", /*set_started=*/true);

    // ---- Marker index lookups (marker_id == index into skeleton.markers(),
    //      same indexing the parent's own observations already use). ----
    std::unordered_map<std::string, int> marker_name_to_id;
    for (int i = 0; i < static_cast<int>(skeleton.markers().size()); ++i)
        marker_name_to_id[skeleton.markers()[i].name] = i;

    auto ref_it = marker_name_to_id.find(group->ref_marker);
    if (ref_it == marker_name_to_id.end()) {
        throw std::runtime_error(fmt::format(
            "run_hierarchical_child_stages: group '{}' ref_marker '{}' is not a marker in "
            "this skeleton",
            group->name, group->ref_marker));
    }
    auto const reference = select_stage_reference(skeleton, ref_it->second, observed_marker_ids);
    if (!reference) {
        Marker const& configured = skeleton.markers()[ref_it->second];
        std::string failure = fmt::format(
            "stage '{}' not tracked: its reference marker '{}' has no observation in the "
            "sequence, and no observed marker on joint '{}' lies within {:.0f} cm of it",
            group->name, configured.name, skeleton.joints()[configured.joint_index].name,
            100.0 * kMaxReferenceSubstituteDistanceM);
        stage_writer.set_stage_status(group->name, "pending");
        stage_writer.flush();
        fmt::print(stderr, "Error: {}\n", failure);
        return failure;
    }
    int const ref_marker_id = reference->marker_id;
    if (ref_marker_id != ref_it->second) {
        SkeletonGroup changed = *group;
        changed.ref_marker = skeleton.markers()[ref_marker_id].name;
        if (std::find(changed.markers.begin(), changed.markers.end(), changed.ref_marker) ==
            changed.markers.end())
            changed.markers.push_back(changed.ref_marker);
        fmt::print(stderr,
                   "Hierarchical stage '{}': ref_marker '{}' has no observation in the sequence; "
                   "using '{}' on the same joint, {:.1f} cm from it\n",
                   changed.name, group->ref_marker, changed.ref_marker,
                   100.0 * reference->distance_m);
        skeleton.add_group(changed.name, changed.joints, changed.markers, changed.freeflyer_joint,
                           changed.ref_marker);
        group = skeleton.get_group(changed.name);
    }

    std::unordered_set<int> stage_marker_ids;
    for (auto const& name : group->markers) {
        auto it = marker_name_to_id.find(name);
        if (it != marker_name_to_id.end())
            stage_marker_ids.insert(it->second);
    }

    // ---- Build the child Tracker. ----
    auto skeleton_ptr = std::make_shared<const Skeleton>(skeleton);
    TrackerConfig child_config =
        build_stage_tracker_config(parent_ctx.tracker_config, overrides, *group);
    auto child_layout = SkeletonLayout::from_groups(skeleton_ptr, {group->name});

    Tracker child_tracker(skeleton_ptr, parent_ctx.cameras_by_id, child_config);
    child_tracker.enable_smoothing(true);

    BatchTrajectoryStream traj_stream(parent_smoothed, *parent_ctx.fk, group->freeflyer_joint);

    // ---- Forward pass: one iteration per parent_smoothed frame, matching
    //      tracker_step = i + 1 exactly (see hierarchical_solver.hpp doc comment). ----
    std::vector<std::string> const parent_owned_markers = compute_parent_owned_markers(
        skeleton, parent_ctx.tracker_config.active_joint_groups, *group);

    // child_tracker's RTS smoother cache has one entry per track_frame() call, including a
    // step without observations (a predicted-only entry, tracked == false) that the loop
    // below `continue`s past. The smoothing pass therefore maps each entry to its tracker step
    // by timestamp (smoothed_step()) and skips the predicted-only ones; the entry's position
    // in the list is no guide.
    // State merge uses build_index_map_from() (storage_index-based); cov_diag
    // merge needs the separate error_index-based map -- see
    // SkeletonLayout::build_error_index_map_from()'s doc comment for why
    // these two are not interchangeable (they diverge whenever a joint has a
    // locked axis). Both layouts are fixed for the whole stage, so compute
    // once rather than per frame.
    auto const merge_map = parent_layout.build_index_map_from(*child_layout);
    auto const error_map = parent_layout.build_error_index_map_from(*child_layout);
    int const n_dof_full = parent_layout.total_storage_dof_count();

    int tracked_steps = 0;  // after the initial one
    for (size_t i = 0; i < parent_smoothed.size(); ++i) {
        auto pose_opt = traj_stream.next();
        if (!pose_opt.has_value()) {
            throw std::runtime_error(fmt::format(
                "run_hierarchical_child_stages: group '{}' trajectory stream exhausted early "
                "at frame {} of {}",
                group->name, i, parent_smoothed.size()));
        }

        int const tracker_step = static_cast<int>(i) + 1;
        double const t_start =
            parent_ctx.start_time + tracker_step * parent_ctx.dt - parent_ctx.dt / 2.0;
        double const t_end = t_start + parent_ctx.dt;
        double const t_effective = t_start + parent_ctx.dt / 2.0;

        // Only MeasurementMode::POSITION entries -- parent_ctx.observations was loaded
        // by SessionReader with this person's own use_relative_observations setting,
        // which (independent of anything hierarchical-solver-specific) also emits a
        // PAIR_DIFF entry for every marker against its own skeleton-tree parent marker
        // (e.g. MRK-wrist.R paired against MRK-elbow.R). Letting that reach
        // build_ref_marker_pair_observations() below made its ref_obs_by_camera lookup
        // pick up the wrist-vs-elbow PAIR_DIFF entry instead of the wrist's own absolute
        // position (last-write-wins, and the PAIR_DIFF entry is appended after the
        // position one) -- poisoning every finger's own rel.position with elbow's pixel
        // offset baked in, silently, every frame. See relative_observations.hpp's own
        // doc comment for the defensive filter on that side too.
        auto all_raw_obs = parent_ctx.observations.get_all_in_range(t_start, t_end);
        std::vector<Observation> raw_for_stage;
        for (auto const& obs : all_raw_obs) {
            if (obs.mode != MeasurementMode::POSITION)
                continue;
            if (obs.marker_id == ref_marker_id || stage_marker_ids.count(obs.marker_id) > 0)
                raw_for_stage.push_back(obs);
        }

        auto stage_obs = build_ref_marker_pair_observations(
            raw_for_stage, ref_marker_id, child_config.pose_noise_std,
            parent_ctx.tracker_config.relative_min_confidence);
        for (auto const& obs : raw_for_stage) {
            if (obs.marker_id == ref_marker_id)
                stage_obs.push_back(obs);
        }

        State const* merged_state = nullptr;

        if (i == 0) {
            child_tracker.initialize_with_fixed_root(stage_obs, pose_opt->position,
                                                     pose_opt->orientation, t_effective);
            // initialize_with_fixed_root() doesn't produce a TrackingResult (no update
            // ran -- there is no prior to predict from at step 0); read the
            // freshly-initialized state directly instead of calling track_frame() again
            // for the same frame. No observations were run through an update either, so
            // there's nothing to merge into obs_blob for this step.
            merged_state = &child_tracker.state();
        } else {
            child_tracker.set_external_root_transform(pose_opt->position, pose_opt->orientation);
            auto result = child_tracker.track_frame(stage_obs, t_effective);
            if (result.tracking_lost) {
                if (!quiet) {
                    fmt::print(stderr, "  Hierarchical stage '{}': tracking lost at step {}\n",
                               group->name, tracker_step);
                }
                continue;  // leave this step's slots as the parent left them (placeholder/NaN)
            }
            merged_state = &child_tracker.state();
            // An update from the reference marker alone says nothing about the joints
            // beyond it, so such a step does not count as tracked.
            if (std::any_of(stage_obs.begin(), stage_obs.end(), [](Observation const& obs) {
                    return obs.mode == MeasurementMode::PAIR_DIFF;
                }))
                ++tracked_steps;

            // ---- Merge obs_blob (forward pass only -- tracking_obs_results has no
            //      is_smoothed dimension). ----
            if (!result.update_info.observations.empty()) {
                auto [absolute_results, reconstructed] = reconstruct_pair_diff_absolute(
                    result.update_info.observations, group->ref_marker);
                stage_writer.patch_obs_results(tracker_step, absolute_results, reconstructed,
                                               parent_owned_markers);
            }
        }

        // ---- Merge state into the parent's tracking_results row (is_smoothed=0). ----
        Eigen::VectorXd const& child_angles = merged_state->joint_angles();
        Eigen::VectorXd const& child_vels = merged_state->joint_velocities();

        std::vector<int> state_indices;
        std::vector<double> state_values;
        state_indices.reserve(2 * merge_map.size());
        state_values.reserve(2 * merge_map.size());
        for (size_t j = 0; j < merge_map.size(); ++j) {
            int const full_idx = merge_map[j];
            state_indices.push_back(6 + full_idx);
            state_values.push_back(child_angles[static_cast<Eigen::Index>(j)]);
            state_indices.push_back(12 + n_dof_full + full_idx);
            state_values.push_back(child_vels[static_cast<Eigen::Index>(j)]);
        }

        // ---- Merge cov_diag: this stage's own covariance for the DOFs it solves,
        //      replacing the placeholder expand_cov_diag_to_full_layout() wrote at
        //      the parent's own write time. ----
        Eigen::VectorXd const child_cov_diag = child_tracker.covariance().diagonal();
        std::vector<int> cov_diag_indices;
        std::vector<double> cov_diag_values;
        cov_diag_indices.reserve(2 * error_map.size());
        cov_diag_values.reserve(2 * error_map.size());
        for (size_t j = 0; j < error_map.size(); ++j) {
            int const full_error_idx = error_map[j];
            int const child_error_idx = static_cast<int>(j);
            cov_diag_indices.push_back(
                parent_layout.error_blob_index(full_error_idx, /*is_velocity=*/false));
            cov_diag_values.push_back(child_cov_diag[child_layout->error_blob_index(
                child_error_idx, /*is_velocity=*/false)]);
            cov_diag_indices.push_back(
                parent_layout.error_blob_index(full_error_idx, /*is_velocity=*/true));
            cov_diag_values.push_back(child_cov_diag[child_layout->error_blob_index(
                child_error_idx, /*is_velocity=*/true)]);
        }

        stage_writer.patch_frame(tracker_step, /*is_smoothed=*/false, state_indices, state_values,
                                 cov_diag_indices, cov_diag_values);
    }

    // ---- Smoothing pass: merge into is_smoothed=1 rows. ----
    auto child_smoothed = child_tracker.smooth();
    // merge_map/error_map/n_dof_full computed once above the forward-pass loop
    // -- reused here unchanged (both layouts are fixed for the whole stage).
    for (auto const& smoothed : child_smoothed) {
        if (!smoothed.tracked)
            continue;
        int const tracker_step =
            smoothed_step(smoothed.timestamp, parent_ctx.start_time, parent_ctx.dt);
        if (tracker_step < 1)
            continue;
        Eigen::VectorXd const& child_angles = smoothed.state.joint_angles();
        Eigen::VectorXd const& child_vels = smoothed.state.joint_velocities();

        std::vector<int> state_indices;
        std::vector<double> state_values;
        state_indices.reserve(2 * merge_map.size());
        state_values.reserve(2 * merge_map.size());
        for (size_t j = 0; j < merge_map.size(); ++j) {
            int const full_idx = merge_map[j];
            state_indices.push_back(6 + full_idx);
            state_values.push_back(child_angles[static_cast<Eigen::Index>(j)]);
            state_indices.push_back(12 + n_dof_full + full_idx);
            state_values.push_back(child_vels[static_cast<Eigen::Index>(j)]);
        }

        Eigen::VectorXd const child_cov_diag = smoothed.covariance_diag;
        std::vector<int> cov_diag_indices;
        std::vector<double> cov_diag_values;
        cov_diag_indices.reserve(2 * error_map.size());
        cov_diag_values.reserve(2 * error_map.size());
        for (size_t j = 0; j < error_map.size(); ++j) {
            int const full_error_idx = error_map[j];
            int const child_error_idx = static_cast<int>(j);
            cov_diag_indices.push_back(
                parent_layout.error_blob_index(full_error_idx, /*is_velocity=*/false));
            cov_diag_values.push_back(child_cov_diag[child_layout->error_blob_index(
                child_error_idx, /*is_velocity=*/false)]);
            cov_diag_indices.push_back(
                parent_layout.error_blob_index(full_error_idx, /*is_velocity=*/true));
            cov_diag_values.push_back(child_cov_diag[child_layout->error_blob_index(
                child_error_idx, /*is_velocity=*/true)]);
        }

        stage_writer.patch_frame(tracker_step, /*is_smoothed=*/true, state_indices, state_values,
                                 cov_diag_indices, cov_diag_values);
    }

    int const steps = static_cast<int>(parent_smoothed.size()) - 1;  // all but the initial one
    auto const failure = never_tracked_message(group->name, tracked_steps, steps);
    stage_writer.set_stage_status(group->name, failure ? "pending" : "complete",
                                  /*set_started=*/false, /*set_completed=*/!failure);
    stage_writer.flush();

    if (failure) {
        fmt::print(stderr, "Error: {}\n", *failure);
    } else if (!quiet) {
        fmt::print(
            "  Hierarchical stage '{}' complete ({} frames, not tracked on {} of {} "
            "steps)\n",
            group->name, parent_smoothed.size(), steps - tracked_steps, steps);
    }
    (void)verbose;
    return failure;
}

}  // namespace

std::optional<StageReference>
select_stage_reference(Skeleton const& skeleton, int ref_marker_id,
                       std::unordered_set<int> const& observed_marker_ids) {
    if (observed_marker_ids.count(ref_marker_id) > 0)
        return StageReference{ref_marker_id, 0.0};

    auto const& markers = skeleton.markers();
    Marker const& configured = markers[ref_marker_id];
    std::optional<StageReference> best;
    for (int i = 0; i < static_cast<int>(markers.size()); ++i) {
        if (markers[i].joint_index != configured.joint_index || observed_marker_ids.count(i) == 0)
            continue;
        double const distance = (markers[i].local_pos - configured.local_pos).norm();
        if (distance <= kMaxReferenceSubstituteDistanceM && (!best || distance < best->distance_m))
            best = StageReference{i, distance};
    }
    return best;
}

std::optional<std::string> never_tracked_message(std::string const& stage_name, int tracked_steps,
                                                 int steps) {
    if (steps <= 0 || tracked_steps > 0)
        return std::nullopt;
    return fmt::format("stage '{}' never tracked after initialisation (lost {} of {} steps)",
                       stage_name, steps, steps);
}

std::vector<std::string>
run_hierarchical_child_stages(PersonContext& parent_ctx,
                              std::vector<StageConfigOverrides> const& stage_overrides,
                              std::vector<SmoothedFrame> const& parent_smoothed,
                              std::string const& db_path, bool verbose, bool quiet) {
    std::vector<std::string> failures;
    if (stage_overrides.empty())
        return failures;

    if (parent_smoothed.empty()) {
        throw std::runtime_error(
            "run_hierarchical_child_stages: parent has no smoothed frames -- hierarchical "
            "mode requires --smooth");
    }

    auto const observed = sequence_marker_ids(parent_ctx, stage_overrides, db_path);
    for (auto const& stage : stage_overrides) {
        if (auto failure = run_one_stage(parent_ctx, stage, parent_smoothed, observed, db_path,
                                         verbose, quiet))
            failures.push_back(std::move(*failure));
    }
    return failures;
}

}  // namespace posetrak
