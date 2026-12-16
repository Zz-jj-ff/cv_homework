"""Fixed operator-only adapters. No simulator state is returned to the planner."""
import contextlib
from unittest.mock import patch
from cv_homework import action_runtime as api

base_grasp = api.safe_grasp
base_place = api.safe_place


def grasp(env, task, arm, name, pre_grasp_dis=.08):
    if task == 'click_bell' and name == 'bell' and arm in ('left','right'):
        tag,actions=env.grasp_actor(env.bell,arm_tag=arm,pre_grasp_dis=.1,grasp_dis=.1,contact_point_id=0)
        if actions:
            env._cv_approach=(str(arm),list(actions[0].target_pose))
        return tag,actions
    if task == 'handover_block' and name == 'block':
        # Opposite regions on an elongated object leave clearance for the other hand.
        group = [0,1,2,3] if arm == 'left' else [4,5,6,7]
        return env.grasp_actor(env.box,arm_tag=arm,pre_grasp_dis=pre_grasp_dis,contact_point_id=group)
    return base_grasp(env,task,arm,name,pre_grasp_dis)


def place(env, task, arm, name, target):
    if task=='click_bell':
        if name!='bell' or target not in ('down','down_short'):
            raise ValueError('Invalid press')
        previous=getattr(env,'_cv_approach',None)
        if previous is None or previous[0]!=str(arm):
            raise ValueError('Missing matching approach')
        pose=previous[1].copy()
        pose[2]-=.045 if target=='down' else .035
        return env.move_to_pose(arm,pose)
    if task != 'handover_block':
        return base_place(env,task,arm,name,target)
    if name != 'block' or (arm,target) not in [('left','exchange'),('right','pad')]:
        raise ValueError('Unsupported object/arm/target binding')
    # Pure translation preserves the grasp orientation. Release is a separate skill.
    p = env.box.get_pose().p
    if target == 'exchange':
        dest = [0.,0.,.99]
    else:
        dest = list(env.target_box.get_pose().p)
        dest[2] += .112
    x,y,z = [float(a-b) for a,b in zip(dest,p)]
    return env.move_by_displacement(arm,x=x,y=y,z=z)


@contextlib.contextmanager
def adapters():
    with patch.object(api,'safe_grasp',grasp),patch.object(api,'safe_place',place):
        yield
