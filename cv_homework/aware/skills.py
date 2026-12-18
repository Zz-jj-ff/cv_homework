"""Public parameter DSL. No actor, pose, success checker or executable Python in a request."""

import ast
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from unittest.mock import patch

from cv_homework import run_agent as agent
from cv_homework import skill_program as v1
from cv_homework.eval80 import stack
from cv_homework.v2_skills import GOALS, LIMIT

STACK = stack.TASK
DUAL = "pick_dual_bottles"
HAND = "handover_block"
BELL = "click_bell"
GOAL = {**GOALS, STACK: stack.GOAL}
NAMES = {
    HAND: ("block",),
    STACK: ("red", "green"),
    BELL: ("bell",),
    DUAL: ("left_bottle", "right_bottle"),
}
TARGETS = {
    HAND: ("exchange", "pad"),
    STACK: ("center", "red", "green"),
    BELL: (),
    DUAL: ("left_target", "right_target"),
}


# (min, max, default). None means required. Values are commands, not measured offsets.
def xyz(lo, hi, default=0):
    return {k: (lo, hi, default) for k in "xyz"}


R = {
    "grasp": (
        {"pre": (0.025, 0.16, 0.08), "depth": (-0.015, 0.035, 0), "pos": (0, 0.25, 0)},
        "free hand -> acquire object",
    ),
    "approach": ({"pre": (0.035, 0.16, 0.1)}, "free hand -> above object; bell fingers close"),
    "align": (xyz(-0.04, 0.04), "after approach -> correct alignment"),
    "lift": ({"z": (0.01, 0.2, 0.1)}, "holding -> raise object"),
    "move_relative": (xyz(-0.18, 0.18), "translate tool"),
    "move_to": (
        {"x": (-0.45, 0.45, None), "y": (-0.35, 0.35, None), "z": (0.76, 1.22, None)},
        "absolute tool position; preserve orientation",
    ),
    "transport": (xyz(-0.05, 0.05), "holding named object -> at target, keep grip"),
    "place": (xyz(-0.05, 0.05), "holding named object -> at target and release"),
    "retreat": (dict(xyz(-0.18, 0.18), z=(-0.18, 0.18, 0.1)), "free hand -> clear space"),
    "rotate": ({"yaw": (-0.79, 0.79, None)}, "turn about world Z at fixed tool position"),
    "open_gripper": ({"pos": (0.7, 1, 1)}, "release, preserve support"),
    "close_gripper": ({"pos": (0, 0.3, 0)}, "tighten; no acquisition"),
    "press": ({"depth": (0.01, 0.075, 0.045)}, "after bell approach -> descend"),
    "wait": ({"cycles": (1, 4, 1)}, "hold both grippers for native delay cycles"),
}
BASE = {
    "grasp_relative": "grasp",
    "place_relative": "place",
    "transport_relative": "transport",
    "hover": "transport",
    "retreat_relative": "retreat",
}
FIELDS = dict(xyz(-0.05, 0.05), clearance=(0, 0.16, 0.07), yaw=(-0.79, 0.79, 0), slope=(-1, 1, 0))
R.update(
    {
        "grasp_relative": (
            {
                **R["grasp"][0],
                **xyz(-0.025, 0.025),
                "entry_x": (-0.04, 0.04, 0),
                "entry_y": (-0.04, 0.04, 0),
            },
            "object-relative grasp; fingers enclose object",
        ),
        "hover": (FIELDS, "held object above reference, retain grip"),
        "transport_relative": (FIELDS, "held object reaches reference, retain grip"),
        "place_relative": (FIELDS, "reach reference and release onto support"),
        "retreat_relative": (
            {"distance": (0.02, 0.18, 0.08), "z": (0, 0.15, 0.05)},
            "free hand clears object; object stays stable",
        ),
    }
)
OLD = {
    "open_gripper": "open",
    "close_gripper": "close",
    "transport": "carry",
    "place": "carry",
    "press": "down",
}


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Op:
    name: str
    arm: str
    obj: str
    target: str
    values: tuple

    @property
    def p(self):
        return dict(self.values)

    @property
    def verb(self):
        v = BASE.get(self.name, self.name)
        return OLD.get(v, v)

    @property
    def effect(self):
        return R[self.name][1]

    def text(self):
        return " ".join(
            [x for x in (self.name, self.arm, self.obj, self.target) if x]
            + [f"{k}={v}" for k, v in self.values if v != R[self.name][0][k][2]]
        )


@lru_cache(None)
def aliases(task):
    result = {}
    for key, item in stack.catalog(task).items():
        a = item.arm
        obj = (
            "bottles"
            if task == DUAL
            else key.split("_")[2]
            if task == STACK and item.verb in ("grasp", "carry")
            else NAMES[task][0]
        )
        target = "targets" if task == DUAL else key.split("_")[-1]
        result[key] = {
            "grasp": f"grasp {a} {obj}" + (" pre=0.045" if key.endswith("_near") else ""),
            "approach": f"approach {a} bell",
            "down": f"press {a}" + (" depth=0.035" if key.endswith("_short") else ""),
            "lift": f"lift {a}" + (" z=0.06" if key.endswith("_short") else ""),
            "carry": f"transport {a} {obj} {target}",
            "open": f"open_gripper {a}",
            "close": f"close_gripper {a}",
            "retreat": f"retreat {a}"
            + ((" x=-0.1" if a == "left" else " x=0.1") + " z=0" if task == HAND else ""),
        }[item.verb]
    return result


def legacy_python(task, steps):
    # V1 names collide with later names, and safe_click auto-selects an arm. Offline only.
    return agent.canonical(v1.compile_steps(task, {"steps": steps}))


def parse_one(task, text):
    parts = text.split()
    ensure(parts and parts[0] in R, "Unknown skill")
    name = parts.pop(0)
    raw = name
    name = BASE.get(raw, raw)
    arm = ""
    obj = ""
    target = ""
    if name != "wait":
        ensure(parts and parts[0] in ("left", "right", "both"), "Expected left/right/both")
        arm = parts.pop(0)
    if raw == "retreat_relative" or name in ("grasp", "approach", "transport", "place"):
        valid = NAMES[task] if arm != "both" else (("bottles",) if task == DUAL else ())
        ensure(parts and parts[0] in valid, "Invalid object")
        obj = parts.pop(0)
        if task == DUAL:
            ensure(obj == ("bottles" if arm == "both" else arm + "_bottle"), "Wrong bottle arm")
        if task == BELL:
            ensure(name == "approach" or raw == "retreat_relative", "Bell only supports approach")
    if name in ("transport", "place"):
        ensure(parts and parts[0] in (*TARGETS[task], "targets"), "Expected destination")
        target = parts.pop(0)
        if task == DUAL:
            ensure(target == ("targets" if arm == "both" else arm + "_target"), "Wrong destination")
        else:
            ensure(target != "targets" and target != obj, "Invalid support")
        if task == HAND:
            ensure(
                (arm, target) in (("left", "exchange"), ("right", "pad")), "Unsupported destination"
            )
    if name == "press":
        ensure(task == BELL and arm != "both", "Press requires one bell arm")
    if arm == "both":
        ensure(name != "move_to", "Two arms cannot share an absolute point")
    schema = R[raw][0]
    given = {}
    for token in parts:
        key, sep, val = token.partition("=")
        ensure(
            sep
            and key in schema
            and key not in given
            and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", val),
            "Invalid parameter " + key[:24],
        )
        x = float(val)
        lo, hi, _ = schema[key]
        ensure(math.isfinite(x) and lo <= x <= hi, "Out of bounds " + key)
        if key == "cycles":
            ensure(x.is_integer(), "Integer cycles only")
        given[key] = int(x) if x.is_integer() else x
    p = {k: given.get(k, default) for k, (_, _, default) in schema.items()}
    ensure(None not in p.values(), "Required parameter missing")
    if name in ("retreat", "align", "move_relative", "rotate"):
        ensure(any(p.values()), "Zero displacement")
    if name == "grasp":
        ensure(p["depth"] < p["pre"], "Contact must be beyond approach")
    if raw == "hover":
        ensure(p["clearance"] > 0, "Hover needs clearance")
    return Op(raw, arm, obj, target, tuple(p.items()))


@lru_cache(8192)
def parse(task, line):
    ensure(isinstance(line, str) and 0 < len(line) <= 240, "Expected bounded instruction")
    items = [parse_one(task, aliases(task).get(x.strip(), x.strip())) for x in line.split("&")]
    if len(items) == 2:
        if [o.arm for o in items] == ["right", "left"]:
            items.reverse()
        ensure([x.arm for x in items] == ["left", "right"], "Parallel order must be left & right")
        ensure(not items[0].obj or items[0].obj != items[1].obj, "Simultaneous same-object access")
        ensure(not items[0].target or items[0].target != items[1].target, "Shared destination")
        ensure(
            not any(x.target and x.target == y.obj for x, y in (items, items[::-1])),
            "Moving support",
        )
    else:
        ensure(len(items) == 1, "Use at most two arms")
    return tuple(items)


def expand(task, line):
    from dataclasses import replace

    ops = parse(task, line)
    if ops[0].arm != "both":
        return ops
    op = ops[0]
    return tuple(
        replace(
            op,
            arm=a,
            obj=a + "_bottle" if op.obj else "",
            target=a + "_target" if op.target else "",
        )
        for a in ("left", "right")
    )


def normalize(task, steps):
    ensure(
        isinstance(steps, list)
        and 1 <= len(steps) <= LIMIT
        and all(isinstance(x, str) for x in steps),
        "Expected 1..9 instruction strings",
    )
    return [" & ".join(op.text() for op in parse(task, line)) for line in steps]


def decode_node(node):
    ensure(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "move"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and not node.keywords
        and len(node.args) == 1,
        "Expected move",
    )
    sub = node.args[0]
    ensure(
        isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Attribute)
        and sub.func.attr == "skill"
        and isinstance(sub.func.value, ast.Name)
        and sub.func.value.id == "self"
        and not sub.keywords
        and len(sub.args) == 1
        and isinstance(sub.args[0], ast.Constant)
        and type(sub.args[0].value) is str,
        "Literal skill only",
    )
    return sub.args[0].value


def compile_plan(task, steps, folder=None):
    seq = normalize(task, steps)
    source = "def play_once(self):\n" + "".join(f"    self.move(self.skill({x!r}))\n" for x in seq)
    with patch.object(agent, "ALLOWED", {"move", "skill"}):
        code = agent.canonical(source, folder)
        ensure(
            [decode_node(stmt.value) for stmt in agent.parse_function(code).body] == seq,
            "AST mismatch",
        )
    return code


def card(task):
    lines = []
    for name, (schema, effect) in R.items():
        if name in BASE:
            continue
        if task == BELL and name in ("grasp", "transport", "place", "lift"):
            continue
        if task != BELL and name == "press":
            continue
        args = "" if name == "wait" else " ARM"
        if name in ("grasp", "approach", "transport", "place"):
            args += " OBJ"
        if name in ("transport", "place"):
            args += " TARGET"
        params = " ".join(
            f"{k} {a}..{b}" + (" required" if d is None else f" default {d}")
            for k, (a, b, d) in schema.items()
        )
        lines.append(f"{name}{args} {params}: {effect}")
    extra = {
        HAND: "left can transport to exchange, right to pad. Second grasp of held object requires exchange. Secure before donor releases.",
        DUAL: "Match object and target side to arm. both uses bottles and targets.",
        STACK: "Use the other block as support or center. No simultaneous motion of support.",
        BELL: "Use one arm for bell approach and press.",
    }[task]
    return (
        f"Goal: {GOAL[task]} OBJ {'/'.join(NAMES[task])}. TARGET {'/'.join(TARGETS[task])}. {extra} "
        "ARM left/right/both. Parallel: one left and one right command separated by & in either order. 1..9 steps. Use fewest necessary steps. Grasp includes approach and closing. Place includes release. Retreat requires a free hand. "
        "Write key=number after positional arguments. Use default values by omitting fields. No brackets or ranges in commands. Nonzero motion. World xyz meters, positive z up. align/move_relative/retreat xyz are displacements. "
        "pre and grasp depth are approach-axis standoffs (depth<pre); press depth down. "
        "transport/place xyz are target offsets. pos normalized, yaw rad, cycles integer. "
        "Image motion is not metric. Numeric edits are hypotheses.\n" + "\n".join(lines)
    )


def repair_card(task, extended):
    text = card(task)
    if not extended:
        return text
    if task != BELL:
        text += """
Extra skills, same arm/object rules. grasp_relative ARM OBJ accepts grasp fields plus object-local xyz each +/-.025 m and optional entry_x,entry_y +/-.04 m (only the approach point). hover / transport_relative / place_relative ARM OBJ TARGET accept target-local xyz +/-.05 m, yaw +/-0.79 rad relative to held orientation, clearance 0..0.16 m (default .07), slope -1..1 (horizontal approach shift along target X per m height). Local XY uses reference heading, Z world up, offsets/yaw/slope default 0. hover stops above (positive clearance); transport_relative reaches target holding; place_relative releases. For staged release use transport_relative then open_gripper. Block reference means on top."""
    return (
        text
        + """
retreat_relative ARM OBJ: free hand moves away in XY distance=.08 (.02.. .18 m) and up z=.05 (0.. .15 m)."""
    )
