"""llama.cpp syntax constraints only. No task plans, successful examples, or numeric clamping."""

import json

from .skills import BELL, DUAL, HAND, NAMES, TARGETS, R


def literal(text):
    return json.dumps(text, ensure_ascii=False)


def options(strings):
    return "(" + " | ".join(map(literal, strings)) + ")"


def productions(task, arm):
    for name, (fields, _) in R.items():
        if name == "wait" or (task == BELL and name in ("grasp", "transport", "place", "lift")):
            continue
        if name == "press" and (task != BELL or arm == "both"):
            continue
        if name == "move_to" and arm == "both":
            continue
        args = ""
        if name in ("grasp", "approach", "transport", "place"):
            if arm == "both" and task != DUAL:
                continue
            objs = (
                NAMES[task] if task != DUAL else [("bottles" if arm == "both" else arm + "_bottle")]
            )
            if name in ("place", "transport"):
                targets = TARGETS[task]
                if task == HAND:
                    targets = ["exchange" if arm == "left" else "pad"]
                if task == DUAL:
                    targets = ["targets" if arm == "both" else arm + "_target"]
                args = options([" " + o + " " + t for o in objs for t in targets if o != t])
            else:
                args = options([" " + o for o in objs])
        nums = []
        for k, (_, _, default) in fields.items():
            param = literal(" " + k + "=") + " number"
            nums.append("(" + param + ")?" if default is not None else param)
        yield " ".join([literal(name + " " + arm), args, *nums])


def grammar(task, old):
    q = literal
    root = (
        q('{"program":[') + ' ref ("," ref){0,8} ' + q('],"reason":') + ' reason "}"'
        if old
        else q('{"steps":[') + ' cmd ("," cmd){0,8} ' + q('],"reason":') + ' reason "}"'
    )
    rules = [
        "root ::= " + root,
        r'number ::= "-"? [0-9] ("." [0-9]{1,5})?',
        r'reason ::= "\"" [^"\\\x00-\x1F]{1,120} "\""',
        r'cmd ::= "\"" (left (" & " right)? | right | both | "wait" (" cycles=" [1-4])?) "\""',
    ]
    if old:
        rules.append("ref ::= cmd | " + options([str(i) for i in range(len(old))]))
    for arm in ("left", "right", "both"):
        rules.append(arm + " ::= " + " | ".join(productions(task, arm)))
    return "\n".join(rules) + "\n"


def menu_grammar(menu):
    replies = [
        json.dumps(
            dict(id=i, why=item["why"], change=item["change"]),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        for i, item in enumerate(menu)
    ]
    return "root ::= " + options(replies) + chr(10)
