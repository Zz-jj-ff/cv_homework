"""Public two-object binding. Only the operator functions access simulator actors."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from cv_homework import (
    course7 as base,
)
from cv_homework import (
    course8 as v8,
)
from cv_homework import (
    course8_edit as ed,
)
from cv_homework import (
    v2_effects,
)
from cv_homework import (
    v2_runtime as rt,
)
from cv_homework import (
    v2_skills as sk,
)
from cv_homework import (
    v9_search as search,
)
from cv_homework import (
    v9_suite as v9,
)

TASK = "stack_blocks_two"
GOAL = "Stack the green block on the red block at the center of the table. Leave both released."
ARMS = ("left", "right")
OBJECTS = ("red", "green")
TARGETS = {"red": "center", "green": "red"}
original = sk.catalog
orig_prompt = sk.prompt
orig_graph = search.graph
orig_schemas = search.schemas
orig_expected = base.expected
orig_analyze = ed.analyze
orig_hints = ed.hints
orig_grasp, orig_place = rt.grasp, rt.place


def catalog(task):
    if task != TASK:
        return original(task)
    result = {}
    for arm in ARMS:
        tag = f"ArmTag('{arm}')"

        def add(key, verb, expr, arm=arm):
            result[key] = sk.Skill(verb, arm, "self.move(self." + expr + "))")

        for obj in OBJECTS:
            for suffix, arg in [("", ""), ("_near", ", pre_grasp_dis=0.045")]:
                add(f"grasp_{arm}_{obj}{suffix}", "grasp", f"safe_grasp({tag}, '{obj}'{arg}")
            for goal in ("center", *OBJECTS):
                if goal != obj:
                    add(
                        f"carry_{arm}_{obj}_to_{goal}",
                        "carry",
                        f"safe_place({tag}, '{obj}', '{goal}'",
                    )
        for verb in ("open", "close"):
            add(verb + "_" + arm, verb, verb + "_gripper(" + tag)
        for suffix, z in [("", 0.1), ("_short", 0.06)]:
            add("lift_" + arm + suffix, "lift", f"move_by_displacement({tag}, z={z}")
        add("retreat_" + arm, "retreat", f"move_by_displacement({tag}, z=0.1")
    return dict(sorted(result.items()))


OPS = catalog(TASK)


def prompt(task, initial=False):
    if task != TASK:
        return orig_prompt(task, initial)
    return (
        f"Goal: {GOAL} Available operations in alphabetical order: "
        + ", ".join(OPS)
        + ". Use exact names. Arms start empty. Grasp acquires the named object with a free arm. "
        "Carry moves the named held object to center or above the named support without releasing. "
        "Lift raises the held object. Open releases. Close tightens. Retreat raises a free arm. "
        "Near shortens approach, short reduces travel. Maximum 9 actions."
    )


def expected(task, steps, i):
    if task != TASK:
        return orig_expected(task, steps, i)
    return OPS[steps[i]].effect


def actors(env):
    import sapien.render as render

    result = {}
    for block in (env.block1, env.block2):
        shape = block.actor.find_component_by_type(render.RenderBodyComponent).render_shapes[0]
        red, green = shape.material.base_color[:2]
        if red == green:
            raise ValueError("Unrecognized block material")
        result["red" if red > green else "green"] = block
    if len(result) != 2:
        raise ValueError("Ambiguous block materials")
    return result


def grasp(env, task, arm, name, pre_grasp_dis=0.08):
    if task != TASK:
        return orig_grasp(env, task, arm, name, pre_grasp_dis)
    return env.grasp_actor(actors(env)[name], arm_tag=arm, pre_grasp_dis=pre_grasp_dis)


def place(env, task, arm, name, target):
    if task != TASK:
        return orig_place(env, task, arm, name, target)
    obj = actors(env)
    if target == name:
        raise ValueError("Self support")
    if target == "center":
        center = env.block1_target_pose
        xyz = list(center.p if hasattr(center, "p") else center[:3])
    else:
        support = obj[target]
        xyz = list(support.get_pose().p)
        xyz[2] += sum(float(x.config["extents"][2]) for x in (support, obj[name]))
    pose = [*xyz, 1.0, 0.0, 0.0, 0.0]
    return env.place_actor(
        obj[name], arm_tag=arm, target_pose=pose, pre_dis=0.06, dis=0.0, is_open=False
    )


def schemas(task):
    if task != TASK:
        return orig_schemas(task)
    return {k: dict(arm=o.arm, verb=o.verb) for k, o in OPS.items()}, list(ARMS)


def graph(task, seq):
    if task != TASK:
        return orig_graph(task, seq)
    held, loc, last, placed = {}, {}, {}, {}
    links, flaws, risks, nodes = [], [], [], []
    for i, key in enumerate(seq):
        op = OPS[key]
        a, v = op.arm, op.verb
        obj = key.split("_")[2] if v in ("grasp", "carry") else held.get(a)
        if a in last:
            links.append([last[a], i, "order:" + a])
        last[a] = i
        if v == "grasp":
            if a in held or obj in held.values():
                flaws.append([i, "occupied", None])
            if obj in loc.values():
                flaws.append([i, "support_in_use", None])
            held[a] = obj
            loc.pop(obj, None)
            placed.pop(obj, None)
        if v in ("lift", "carry", "close") and (not obj or held.get(a) != obj):
            flaws.append([i, "holding:" + str(obj), None])
        if v == "lift" and obj:
            loc.pop(obj, None)
        if v == "carry":
            dest = key.split("_")[-1]
            if dest in held.values():
                flaws.append([i, "moving_support", None])
            if dest in placed:
                links.append([placed[dest], i, "support:" + dest])
            loc[obj] = dest
        if v == "open":
            if obj:
                held.pop(a)
                placed[obj] = i
            else:
                flaws.append([i, "empty_release", None])
        if v == "retreat" and a in held:
            flaws.append([i, "occupied", None])
        nodes.append(dict(skill=key, arm=a, object=obj, verb=v))
    missing = [f"{o}@{t}" for o, t in TARGETS.items() if loc.get(o) != t or o not in placed]
    missing.extend("release:" + a for a in held)
    flaws.extend([len(seq), x, None] for x in missing)
    return dict(nodes=nodes, links=links, flaws=flaws, risks=risks, missing=missing)


def analyze(task, steps):
    if task != TASK:
        return orig_analyze(task, steps)
    g = graph(task, steps)
    return dict(
        issues=[dict(index=i, kind=x) for i, x, _ in g["flaws"]],
        links=[[j for j, k, _ in g["links"] if k == i] for i in range(len(steps))],
    )


def hints(task, history, log, mode):
    if task != TASK:
        return orig_hints(task, history, log, mode)
    steps = history[-1]
    issues = analyze(task, steps)["issues"]
    ans = dict(
        current=dict(enumerate(steps)), symbolic_conflicts=issues, repeated=steps in history[:-1]
    )
    if issues:
        ans["first_conflict"] = issues[0]["index"]
    return ans


@contextmanager
def bind():
    with ExitStack() as ctx:
        for mod, key, func in [
            (sk, "catalog", catalog),
            (base, "catalog", catalog),
            (v2_effects, "catalog", catalog),
            (v8, "prompt", prompt),
            (v9, "prompt", prompt),
            (base, "expected", expected),
            (search, "graph", graph),
            (search, "schemas", schemas),
            (v8, "hints", hints),
            (v8, "analyze", analyze),
            (ed, "analyze", analyze),
            (rt, "grasp", grasp),
            (rt, "place", place),
        ]:
            ctx.enter_context(patch.object(mod, key, func))
        yield
