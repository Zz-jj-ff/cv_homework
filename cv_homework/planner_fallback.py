"""Optional MPLib planner backend for hosts where cuRobo cannot be compiled."""
import contextlib
import atexit
import json
import os
import sys
import time
import types

import numpy as np

_CLIK_STATS = {
    "calls": 0,
    "successes": 0,
    "failures": 0,
    "attempts": 0,
    "seconds": 0.0,
}


def _dump_clik_stats():
    if os.getenv("ROBOTWIN_PLANNER_STATS") == "1":
        print("PLANNER_STATS " + json.dumps(_CLIK_STATS, sort_keys=True), flush=True)


atexit.register(_dump_clik_stats)


def _to_mplib_pose(pose):
    from mplib.pymp import Pose as MplibPose

    if isinstance(pose, MplibPose):
        return pose
    if hasattr(pose, "p") and hasattr(pose, "q"):
        return MplibPose(
            p=np.asarray(pose.p, dtype=np.float64),
            q=np.asarray(pose.q, dtype=np.float64),
        )
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,):
        raise ValueError("Expected a seven-element pose")
    return MplibPose(p=values[:3], q=values[3:])


class MplibPlannerAdapter:
    def __init__(self, urdf_path, srdf_path, move_group, origin_pose,
                 robot_entity, scene, planner_type='mplib_RRT'):
        from envs.robot.planner import MplibPlanner

        planning_scene = (
            scene
            if os.getenv('ROBOTWIN_MPLIB_LIVE_SCENE', '1') == '1'
            else None
        )
        self._planner = MplibPlanner(
            urdf_path,
            srdf_path,
            move_group,
            origin_pose,
            robot_entity,
            planner_type=planner_type,
            scene=planning_scene,
        )
        if planning_scene is None:
            self._planner.planner.set_base_pose(_to_mplib_pose(origin_pose))

    def _direct_clik_path(self, curr_joint_pos, target_pose):
        """Solve CLIK without collision rejection and linearly interpolate joints."""
        _CLIK_STATS["calls"] += 1
        call_started = time.monotonic()
        planner = self._planner.planner
        goal_pose = _to_mplib_pose(target_pose)
        goal_pose = planner._transform_goal_to_wrt_base(goal_pose)
        start_qpos = planner.pad_move_group_qpos(
            np.asarray(curr_joint_pos, dtype=np.float64)
        )
        move_link_idx = planner.link_name_2_idx[planner.move_group]
        best_qpos = None
        best_error = None
        best_norm = np.inf
        restarts = max(1, int(os.getenv('ROBOTWIN_CLIK_RESTARTS', '20')))
        attempts_used = 0
        started = time.monotonic()
        for attempt in range(restarts):
            attempts_used = attempt + 1
            if attempt == 0:
                initial_qpos = start_qpos
            else:
                initial_qpos = planner.pinocchio_model.get_random_configuration()
            ik_qpos, success, error = planner.pinocchio_model.compute_IK_CLIK(
                move_link_idx,
                goal_pose,
                initial_qpos,
                [],
            )
            if not success or ik_qpos is None or not np.all(np.isfinite(ik_qpos)):
                continue
            error_norm = float(np.linalg.norm(error))
            if error_norm < best_norm:
                best_qpos, best_error, best_norm = ik_qpos, error, error_norm
            if error_norm < 1e-4:
                break
        if best_qpos is None:
            _CLIK_STATS["failures"] += 1
            _CLIK_STATS["attempts"] += attempts_used
            _CLIK_STATS["seconds"] += time.monotonic() - call_started
            return {
                "status": "IK Failed! direct CLIK did not converge.",
            }

        joint_indices = np.asarray(planner.move_group_joint_indices)
        start = np.asarray(start_qpos[joint_indices], dtype=np.float64)
        target = np.asarray(best_qpos[joint_indices], dtype=np.float64)
        max_delta = float(np.max(np.abs(target - start)))
        steps = int(np.clip(np.ceil(max_delta / 0.01), 20, 300))
        position = np.linspace(start, target, steps, dtype=np.float64)
        duration = max((steps - 1) / 250.0, 1e-3)
        velocity = np.repeat(
            ((target - start) / duration).reshape(1, -1),
            steps,
            axis=0,
        )
        _CLIK_STATS["successes"] += 1
        _CLIK_STATS["attempts"] += attempts_used
        _CLIK_STATS["seconds"] += time.monotonic() - call_started
        return {
            "status": "Success",
            "position": position,
            "velocity": velocity,
            "backend": "direct_clik",
            "direct_clik_error": np.asarray(best_error),
            "clik_attempts": attempts_used,
            "clik_seconds": time.monotonic() - started,
        }

    def plan_path(self, curr_joint_pos, target_gripper_pose,
                  constraint_pose=None, arms_tag=None):
        if os.getenv('ROBOTWIN_MPLIB_DIRECT_ONLY', '0') == '1':
            result = {"status": "Skipped RRT; direct CLIK only"}
        else:
            result = self._planner.plan_path(
                now_qpos=curr_joint_pos,
                target_pose=_to_mplib_pose(target_gripper_pose),
                use_point_cloud=False,
                use_attach=False,
                arms_tag=arms_tag,
            )
        if result.get("status") != "Success":
            fallback = self._direct_clik_path(curr_joint_pos, target_gripper_pose)
            if fallback.get("status") == "Success":
                fallback["fallback_from"] = result.get("status")
                return fallback
        return result

    def plan_batch(self, curr_joint_pos, target_gripper_pose_list,
                   constraint_pose=None, arms_tag=None):
        results = []
        for target_pose in target_gripper_pose_list:
            results.append(self.plan_path(
                curr_joint_pos,
                _to_mplib_pose(target_pose),
                constraint_pose=constraint_pose,
                arms_tag=arms_tag,
            ))
        return {
            'status': [result.get('status', 'Fail') for result in results],
            'position': [result.get('position') for result in results],
            'velocity': [result.get('velocity') for result in results],
        }

    def plan_grippers(self, now_val, target_val):
        return self._planner.plan_grippers(now_val, target_val)

    def update_point_cloud(self, world_pcd, resolution=0.02):
        # SapienPlanningWorld reads the live scene, so no point-cloud refresh is needed.
        return None

    def reset(self, **kwargs):
        return None


@contextlib.contextmanager
def mplib_planner_fallback():
    """Replace only Robot.set_planner; official files remain unchanged on disk."""
    if os.getenv('ROBOTWIN_PLANNER', 'curobo') != 'mplib':
        yield
        return

    # envs.robot.robot imports CuroboPlanner at module import time. Provide
    # import-only placeholders so the optional class can be defined, then
    # replace Robot.set_planner below before any placeholder is executed.
    for name in list(sys.modules):
        if name == 'curobo' or name.startswith('curobo.'):
            sys.modules.pop(name, None)

    class _Placeholder:
        pass

    logger = types.SimpleNamespace(setup_logger=lambda **kwargs: None)
    modules = {
        'curobo': {},
        'curobo.types': {},
        'curobo.types.math': {'Pose': _Placeholder},
        'curobo.types.robot': {'JointState': _Placeholder},
        'curobo.wrap': {},
        'curobo.wrap.reacher': {},
        'curobo.wrap.reacher.motion_gen': {
            'MotionGen': _Placeholder,
            'MotionGenConfig': _Placeholder,
            'MotionGenPlanConfig': _Placeholder,
            'PoseCostMetric': _Placeholder,
        },
        'curobo.util': {'logger': logger},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        sys.modules[name] = module

    from envs.robot import robot as robot_module

    original = robot_module.Robot.set_planner

    def set_planner(self, scene=None):
        self.communication_flag = False
        requested = os.getenv('ROBOTWIN_MPLIB_PLANNER', '').strip()
        left_planner_type = requested or self.left_planner_type
        right_planner_type = requested or self.right_planner_type
        self.left_planner = MplibPlannerAdapter(
            self.left_urdf_path,
            self.left_srdf_path,
            self.left_move_group,
            self.left_entity_origion_pose,
            self.left_entity,
            scene,
            left_planner_type,
        )
        self.right_planner = MplibPlannerAdapter(
            self.right_urdf_path,
            self.right_srdf_path,
            self.right_move_group,
            self.right_entity_origion_pose,
            self.right_entity,
            scene,
            right_planner_type,
        )
        self.left_mplib_planner = self.left_planner
        self.right_mplib_planner = self.right_planner

    robot_module.Robot.set_planner = set_planner
    try:
        yield
    finally:
        robot_module.Robot.set_planner = original
