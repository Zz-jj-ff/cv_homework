"""Small, auditable API candidate table used by visual repair."""


DEFAULT_CANDIDATES = ['move_by_displacement', 'move_to_pose']

CANDIDATES_BY_FAILURE = {
    'grasp_empty': ['safe_grasp', 'safe_place', 'move_by_displacement', 'close_gripper'],
    'misaligned': ['safe_grasp', 'move_by_displacement', 'move_to_pose'],
    'slip': ['close_gripper', 'safe_grasp', 'safe_place', 'move_by_displacement'],
    'collision': ['back_to_origin', 'move_by_displacement', 'safe_grasp'],
    'execution_not_performed': ['close_gripper', 'back_to_origin', 'move_to_pose', 'safe_grasp'],
    'unknown': ['safe_grasp', 'safe_place', 'move_by_displacement', 'move_to_pose'],
}


def candidates_for_failure(failure_type, limit=4, include_structural=True):
    values = CANDIDATES_BY_FAILURE.get(failure_type, DEFAULT_CANDIDATES)
    if not include_structural:
        values = [value for value in values if not value.startswith('safe_')]
    return list(values[:max(0, limit)])
