"""Safe action resolution shared by the runner and simulator verifier.

The generated policy only sees opaque object/target names.  The resolver turns those
names into official action tuples inside the operator process.  It never returns
poses, actor handles, success flags, or other hidden simulator state to the model.
"""
import ast


SAFE_OBJECT_ALIASES = {
    'pick_dual_bottles': {
        'left_bottle': 'bottle1',
        'right_bottle': 'bottle2',
    },
    'handover_block': {'block': 'box'},
    'click_bell': {
        'bell': 'bell',
    },
}

SAFE_TARGET_ALIASES = {
    'pick_dual_bottles': {
        'left_target': 'left_target_pose',
        'right_target': 'right_target_pose',
    },
}

SAFE_SKILLS = {'safe_grasp', 'safe_place', 'safe_click'}


def _arm(value):
    if value not in {'left', 'right'}:
        raise ValueError('arm_tag must resolve to left or right')
    return value


def _alias(task_name, table, value, kind):
    aliases = table.get(task_name, {})
    if value not in aliases:
        allowed = ', '.join(sorted(aliases)) or '(none)'
        raise ValueError(f'Unknown {kind} alias; allowed: {allowed}')
    return aliases[value]


def safe_grasp(env, task_name, arm_tag, object_name, pre_grasp_dis=0.08):
    """Return an official grasp action tuple using an opaque object alias."""
    arm = _arm(arm_tag)
    actor_name = _alias(task_name, SAFE_OBJECT_ALIASES, object_name, 'object')
    actor = getattr(env, actor_name, None)
    if actor is None:
        raise ValueError(f'Task does not expose required object alias: {object_name}')
    if object_name.startswith('left_') and arm != 'left':
        raise ValueError('left_bottle must be grasped with the left arm')
    if object_name.startswith('right_') and arm != 'right':
        raise ValueError('right_bottle must be grasped with the right arm')
    distance = float(pre_grasp_dis)
    if not 0.0 <= distance <= 0.25:
        raise ValueError('pre_grasp_dis must be in [0, 0.25]')
    return env.grasp_actor(actor, arm_tag=arm, pre_grasp_dis=distance)


def safe_place(env, task_name, arm_tag, object_name, target_name):
    """Return an official place action tuple using opaque object/target aliases."""
    arm = _arm(arm_tag)
    if object_name.startswith('left_') and arm != 'left':
        raise ValueError('left_bottle must be placed with the left arm')
    if object_name.startswith('right_') and arm != 'right':
        raise ValueError('right_bottle must be placed with the right arm')
    actor_name = _alias(task_name, SAFE_OBJECT_ALIASES, object_name, 'object')
    if task_name == 'handover_block':
        if target_name == 'exchange' and arm == 'left':
            return env.place_actor(env.box, arm_tag=arm, target_pose=list(env.block_middle_pose),
                                   pre_dis=0.03, dis=0.0, is_open=False)
        if target_name == 'pad' and arm == 'right':
            target = env.target_box.get_pose()
            pose = [*target.p, *target.q]
            pose[2] += 0.11
            return env.place_actor(env.box, arm_tag=arm, target_pose=pose,
                                   pre_dis=0.05, dis=0.0, is_open=True)
        raise ValueError('Invalid transfer arm or destination')
    pose_name = _alias(task_name, SAFE_TARGET_ALIASES, target_name, 'target')
    actor = getattr(env, actor_name, None)
    target_pose = getattr(env, pose_name, None)
    if actor is None or target_pose is None:
        raise ValueError(f'Task does not expose required place alias: {object_name}/{target_name}')
    return env.place_actor(
        actor,
        target_pose=target_pose,
        arm_tag=arm,
        functional_point_id=0,
        pre_dis=0.0,
        dis=0.0,
        is_open=False,
    )


def safe_click(env, task_name, object_name):
    """Perform the fixed click_bell semantic contact sequence.

    Arm selection happens inside the operator process from the official actor
    pose. No pose or actor handle is returned to generated code.
    """
    if task_name != 'click_bell':
        raise ValueError('safe_click is only registered for click_bell')
    actor_name = _alias(
        task_name, SAFE_OBJECT_ALIASES, object_name, 'object'
    )
    actor = getattr(env, actor_name, None)
    if actor is None:
        raise ValueError('Task does not expose the bell actor')
    arm = 'right' if actor.get_pose().p[0] > 0 else 'left'
    _, grasp_pose = env.choose_grasp_pose(
        actor,
        arm_tag=arm,
        pre_dis=0.1,
        target_dis=0.1,
        contact_point_id=0,
    )
    arm_tag, grasp_actions = env.grasp_actor(
        actor,
        arm_tag=arm,
        pre_grasp_dis=0.1,
        grasp_dis=0.1,
        contact_point_id=0,
    )
    down_pose = list(grasp_pose)
    down_pose[2] -= 0.045
    _, down_actions = env.move_to_pose(arm_tag, down_pose)
    # click_bell's official play_once checks success immediately after contact.
    # Ending at the contact pose lets the outer final check observe stage success;
    # retracting in the same move would erase the contact before that check.
    return arm_tag, grasp_actions + down_actions


def resolve_safe_skill(env, task_name, name, args, kwargs):
    if name == 'safe_grasp':
        return safe_grasp(env, task_name, *args, **kwargs)
    if name == 'safe_place':
        return safe_place(env, task_name, *args, **kwargs)
    if name == 'safe_click':
        return safe_click(env, task_name, *args, **kwargs)
    raise ValueError(f'Unknown safe skill: {name}')


def evaluate_action(env, task_name, node, arm_tag_factory):
    """Interpret one whitelisted action expression without executing arbitrary Python."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [evaluate_action(env, task_name, item, arm_tag_factory) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(evaluate_action(env, task_name, item, arm_tag_factory) for item in node.elts)
    if isinstance(node, ast.UnaryOp):
        value = evaluate_action(env, task_name, node.operand, arm_tag_factory)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise ValueError('Unsupported unary operator')
    if isinstance(node, ast.Call):
        args = [evaluate_action(env, task_name, item, arm_tag_factory) for item in node.args]
        kwargs = {
            item.arg: evaluate_action(env, task_name, item.value, arm_tag_factory)
            for item in node.keywords
        }
        if isinstance(node.func, ast.Name):
            if node.func.id != 'ArmTag':
                raise ValueError('Only ArmTag may be called directly')
            return arm_tag_factory(*args, **kwargs)
        if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Name):
            raise ValueError('Invalid action call')
        if node.func.value.id != 'self':
            raise ValueError('Only self action calls are allowed')
        if node.func.attr in SAFE_SKILLS:
            return resolve_safe_skill(env, task_name, node.func.attr, args, kwargs)
        return getattr(env, node.func.attr)(*args, **kwargs)
    raise ValueError('Unsupported action expression')
