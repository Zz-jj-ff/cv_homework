"""Operator-only binding. All geometry, joint state and actor handles stay here."""

from unittest.mock import patch

from cv_homework import action_runtime, v2_runtime
from cv_homework import run_agent as agent
from cv_homework.eval80 import engine, stack

from .skills import BELL, HAND, STACK, decode_node, ensure, expand

execute_original = engine.execute


def command(env, task, op, tag):
    p = op.p
    arm = tag(op.arm)
    name = op.name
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
