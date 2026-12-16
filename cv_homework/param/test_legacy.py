"""Compare the actual arguments passed to a recording RoboTwin API, not just token spelling."""

import ast
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cv_homework import action_runtime as api
from cv_homework import v2_runtime, v2_skills
from cv_homework.eval80 import stack

from .runtime import evaluate
from .skills import GOAL, compile_plan


class Actor:
    config = {"extents": [0.02, 0.02, 0.02]}

    def get_pose(self):
        return SimpleNamespace(p=[0.1, 0.12, 0.83])


class Recorder:
    plan_success = True
    box, bell, bottle1, bottle2, target_box = Actor(), Actor(), Actor(), Actor(), Actor()
    left_target_pose = [0.2, 0, 0.95, 1, 0, 0, 0]
    right_target_pose = [-0.2, 0, 0.95, 1, 0, 0, 0]
    block1_target_pose = [0, 0, 0.8, 1, 0, 0, 0]

    def __init__(self, arm):
        self._cv_approach = (arm, [0.1, 0.1, 0.9, 1, 0, 0, 0])

    def move(self, *actions):
        return actions

    def grasp_actor(
        self, actor, arm_tag, pre_grasp_dis=0.1, grasp_dis=0, gripper_pos=0, contact_point_id=None
    ):
        return arm_tag, [
            SimpleNamespace(
                target_pose=[0.1, 0.1, 0.9, 1, 0, 0, 0],
                actor=actor,
                contact=contact_point_id,
                pre=pre_grasp_dis,
                depth=grasp_dis,
                pos=gripper_pos,
            )
        ]

    def place_actor(self, actor, arm_tag, target_pose, **kwargs):
        return arm_tag, [
            SimpleNamespace(
                actor=actor, action="move", target_pose=list(target_pose), options=kwargs
            )
        ]

    def move_by_displacement(self, arm, x=0, y=0, z=0):
        return arm, [SimpleNamespace(action="move", target_pose=[x, y, z, 1, 0, 0, 0])]

    def move_to_pose(self, arm, pose):
        return arm, pose

    def open_gripper(self, arm, pos=1):
        return arm, [("open", pos)]

    def close_gripper(self, arm, pos=0):
        return arm, [("close", pos)]


class Compatibility(unittest.TestCase):
    def test_native_calls(self):
        with (
            stack.bind(),
            v2_runtime.adapters(),
            patch.object(stack, "actors", return_value=dict(red=Actor(), green=Actor())),
        ):
            count = 0
            for task in GOAL:
                for key, skill in stack.catalog(task).items():
                    with self.subTest(task=task, key=key):
                        old = v2_skills.compile_plan(task, [key])
                        new = compile_plan(task, [key])

                        def node(src):
                            return ast.parse(src).body[0].body[0].value

                        before = api.evaluate_action(Recorder(skill.arm), task, node(old), str)
                        after = evaluate(Recorder(skill.arm), task, node(new), str)
                        self.assertEqual(before, after)
                        count += 1
            self.assertEqual(count, 55)
