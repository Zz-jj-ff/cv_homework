"""Operator-only binding. All geometry, joint state and actor handles stay here."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

from cv_homework import action_runtime, v2_runtime
from cv_homework import run_agent as agent
from cv_homework.eval80 import engine, stack

from .skills import BASE, BELL, DUAL, HAND, STACK, decode_node, ensure, expand

execute_original = engine.execute


def command(env, task, op, tag):
    p = op.p
    arm = tag(op.arm)
    name = op.name
    if name in BASE:
        return relative(env, task, op, tag)
    if name in ("grasp", "approach"):
        actor = (
            stack.actors(env)[op.obj]
            if task == STACK
            else getattr(env, action_runtime.SAFE_OBJECT_ALIASES[task][op.obj])
        )
        points = None
        if task == HAND:
            points = [0, 1, 2, 3] if op.arm == "left" else [4, 5, 6, 7]
        if task == BELL:
            points = 0
        pre = p["pre"]
        a, actions = env.grasp_actor(
            actor,
            arm_tag=arm,
            pre_grasp_dis=pre,
            grasp_dis=p.get("depth", pre),
            gripper_pos=p.get("pos", 0),
            contact_point_id=points,
        )
        ensure(actions and actions[0].target_pose is not None, "No approach")
        if name == "approach":
            if task == BELL:
                env._cv_approach = (op.arm, list(actions[0].target_pose))
            else:
                actions = actions[:1]
        return a, actions
    if name in ("place", "transport"):
        resolve = stack.place if task == STACK else v2_runtime.place
        a, actions = resolve(env, task, arm, op.obj, op.target)
        ensure(actions, "No target")
        for x in actions:
            if x.action == "move":
                pose = list(x.target_pose)
                pose[:3] = [pose[i] + p[k] for i, k in enumerate("xyz")]
                x.target_pose = pose
        if name == "place":
            actions = actions + env.open_gripper(arm)[1]
        return a, actions
    if name in ("lift", "move_relative", "retreat", "align"):
        if name == "align" and task == BELL:
            side, pose = env._cv_approach
            ensure(side == op.arm, "Wrong arm")
            pose[:3] = [pose[i] + p[k] for i, k in enumerate("xyz")]
            return env.move_to_pose(arm, list(pose))
        return env.move_by_displacement(arm, **p)
    if name == "press":
        side, pose = env._cv_approach
        ensure(side == op.arm, "Wrong arm")
        goal = list(pose)
        goal[2] -= p["depth"]
        return env.move_to_pose(arm, goal)
    if name in ("rotate", "move_to"):
        pose = list(
            env.robot.get_left_ee_pose() if op.arm == "left" else env.robot.get_right_ee_pose()
        )
        if name == "rotate":
            from transforms3d.quaternions import axangle2quat, qmult

            pose[3:] = qmult(axangle2quat([0, 0, 1], p["yaw"]), pose[3:]).tolist()
        else:
            pose[:3] = [p[k] for k in "xyz"]
        return env.move_to_pose(arm, pose)
    if name == "open_gripper":
        return env.open_gripper(arm, pos=p["pos"])
    if name == "close_gripper":
        return env.close_gripper(arm, pos=p["pos"])
    raise ValueError("Unsupported command")


def evaluate(env, task, node, tag):
    ops = expand(task, decode_node(node))
    if not env.plan_success:
        return False
    if ops[0].name == "wait":
        env.delay(ops[0].p["cycles"], save_freq=-1)
        return bool(env.plan_success)
    return env.move(*(command(env, task, o, tag) for o in ops))


def execute(*args, **kw):
    with (
        patch.object(agent, "ALLOWED", {"move", "skill"}),
        patch.object(agent, "evaluate_action", evaluate),
    ):
        return execute_original(*args, **kw)


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def heading(q):
    x = quat2mat(q)[:, 0]
    ensure(np.linalg.norm(x[:2]) > 1e-5, "Undefined reference heading")
    return rot(np.arctan2(x[1], x[0]))


def reference(env, task, op, obj):
    # Reuse the same public target bindings as the parent adapter.
    if task == STACK:
        if op.target == "center":
            dest = env.block1_target_pose
            return np.array(dest.p if hasattr(dest, "p") else dest[:3], float), np.eye(3)
        ref = stack.actors(env)[op.target]
        pose = ref.get_pose()
        point = np.array(pose.p, float)
        point[2] += sum(float(o.config["extents"][2]) for o in (obj, ref))
        return point, heading(pose.q)
    if task == DUAL:
        dest = getattr(env, action_runtime.SAFE_TARGET_ALIASES[task][op.target])
        return np.array(dest[:3], float), heading(dest[3:])
    if task == HAND and op.target == "exchange":
        return np.array([0.0, 0.0, 0.99]), np.eye(3)
    ensure(task == HAND and op.target == "pad", "Unknown reference")
    pose = env.target_box.get_pose()
    return np.array(pose.p) + [0.0, 0.0, 0.112], heading(pose.q)


def waypoints(ee, anchor, target, frame, p):
    # Rigid grasp assumption. Rotate the tool around the held anchor, not world origin.
    yaw = rot(p["yaw"])
    point = target + frame @ np.array([p[k] for k in "xyz"])
    end = point + yaw @ (np.array(ee[:3]) - anchor)
    q = mat2quat(yaw @ quat2mat(ee[3:]))
    high = end + frame @ np.array([p["slope"], 0.0, 1.0]) * p["clearance"]
    return [np.r_[xyz, q].tolist() for xyz in (high, end)]


def relative(env, task, op, tag):
    obj = (
        stack.actors(env)[op.obj]
        if task == STACK
        else getattr(env, action_runtime.SAFE_OBJECT_ALIASES[task][op.obj])
    )
    arm = tag(op.arm)
    p = op.p
    pose = obj.get_pose()
    if op.name == "grasp_relative":
        native = replace(
            op,
            name="grasp",
            values=tuple((k, v) for k, v in op.values if k in ("pre", "depth", "pos")),
        )
        a, actions = command(env, task, native, tag)
        delta = heading(pose.q) @ np.array([p[k] for k in "xyz"])
        for idx, act in enumerate(actions):
            if act.action == "move":
                goal = list(act.target_pose)
                entry = (
                    heading(pose.q) @ np.array([p["entry_x"], p["entry_y"], 0])
                    if idx == 0
                    else np.zeros(3)
                )
                goal[:3] = (np.array(goal[:3]) + delta + entry).tolist()
                act.target_pose = goal
        return a, actions
    ee = env.robot.get_left_ee_pose() if op.arm == "left" else env.robot.get_right_ee_pose()
    if op.name == "retreat_relative":
        direction = np.array(ee[:2]) - pose.p[:2]
        norm = np.linalg.norm(direction)
        if norm < 1e-4:
            direction = np.array([-1.0 if op.arm == "left" else 1.0, 0.0])
        else:
            direction /= norm
        dx, dy = direction * p["distance"]
        return env.move_by_displacement(arm, x=float(dx), y=float(dy), z=p["z"])
    anchor = obj.get_functional_point(0, "pose").p if task == DUAL else pose.p
    target, frame = reference(env, task, op, obj)
    high, end = waypoints(ee, anchor, target, frame, p)
    actions = []
    if p["clearance"]:
        actions.extend(env.move_to_pose(arm, high)[1])
    if op.name != "hover":
        actions.extend(env.move_to_pose(arm, end)[1])
    if op.name == "place_relative":
        actions.extend(env.open_gripper(arm)[1])
    return arm, actions
