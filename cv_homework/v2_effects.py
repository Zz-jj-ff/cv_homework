"""Infer visual expectations from public operations and the current objective."""
from cv_homework.v2_skills import catalog


def expected(task, steps, index):
    entries=catalog(task)
    op=entries[steps[index]]
    holders=set()
    for s in steps[:index]:
        prior=entries[s]
        if prior.verb=='grasp':
            holders.add(prior.arm)
        if prior.verb=='open':
            holders.discard(prior.arm)
    if op.verb=='open':
        others=holders-{op.arm}
        if others:
            arm=sorted(others)[0]
            return (f'The {op.arm} fingers release but the {arm} gripper must keep holding the '
                    'object above the table. A fall onto the table is a failure even if the fingers opened.')
        if task=='handover_block':
            return 'The block comes to rest on the blue pad. Landing elsewhere is a failure.'
        return 'Fingers separate. Check for unintended loss of the object.'
    if op.verb=='grasp' and holders-{op.arm}:
        return 'Both grippers support the same object. A displaced or falling object indicates failure.'
    if op.arm=='both' and op.verb in ('carry','lift'):
        return op.effect+' Both bottles must follow. One stationary bottle is a failure.'
    return op.effect
