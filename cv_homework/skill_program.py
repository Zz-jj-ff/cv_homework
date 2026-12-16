"""Compile a model-selected skill sequence to the existing restricted Python AST."""
import json

BOTH = {
    'grasp_both': "self.safe_grasp(ArmTag('left'), 'left_bottle'), self.safe_grasp(ArmTag('right'), 'right_bottle')",
    'lift_both': "self.move_by_displacement(ArmTag('left'), z=0.1), self.move_by_displacement(ArmTag('right'), z=0.1)",
    'lift_both_short': "self.move_by_displacement(ArmTag('left'), z=0.06), self.move_by_displacement(ArmTag('right'), z=0.06)",
    'hold_both': "self.close_gripper(ArmTag('left')), self.close_gripper(ArmTag('right'))",
    'place_both': "self.safe_place(ArmTag('left'), 'left_bottle', 'left_target'), self.safe_place(ArmTag('right'), 'right_bottle', 'right_target')",
    'open_both': "self.open_gripper(ArmTag('left')), self.open_gripper(ArmTag('right'))",
}
TRANSFER = {
    'grasp_left': "self.safe_grasp(ArmTag('left'), 'block')",
    'lift_left_short': "self.move_by_displacement(ArmTag('left'), z=0.05)",
    'lift_left': "self.move_by_displacement(ArmTag('left'), z=0.12)",
    'present_left': "self.safe_place(ArmTag('left'), 'block', 'exchange')",
    'grasp_right': "self.safe_grasp(ArmTag('right'), 'block')",
    'release_left': "self.open_gripper(ArmTag('left'))",
    'retreat_left': "self.move_by_displacement(ArmTag('left'), x=-0.1)",
    'place_right': "self.safe_place(ArmTag('right'), 'block', 'pad')",
    'release_right': "self.open_gripper(ArmTag('right'))",
}
SKILLS = {'pick_dual_bottles': BOTH, 'handover_block': TRANSFER,
          'click_bell': {'press': "self.safe_click('bell')", 'return_left': "self.back_to_origin(ArmTag('left'))"}}
TASKS = {
    'pick_dual_bottles': 'Grasp both bottles, lift them, and move them to their targets without opening the grippers.',
    'handover_block': 'Lift the red block with the left hand. Present at exchange. Secure the right grasp before releasing and retracting the left arm. Place on the blue pad with the right hand.',
    'click_bell': 'Press the bell once.',
}


def prompt(task):
    return ('Plan from the head and left wrist RGB images. Return only JSON '
            '{"steps":["skill_name"]}. Use 1 to 8 skills. Do not repeat identical steps. '
            'The allowed skills are listed alphabetically. Select only necessary actions in execution order. '
            'place_right automatically opens. Task: ' + TASKS[task] +
            ' Allowed actions: ' + json.dumps(sorted(set(SKILLS[task]) - {'hold_both', 'lift_left_short', 'lift_both_short'})))


def compile_steps(task, result):
    steps = result.get('steps') if isinstance(result, dict) else None
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError('Expected 1 to 8 skill names')
    if any(not isinstance(step, str) or step not in SKILLS[task] for step in steps):
        raise ValueError('Unknown skill')
    if task == 'handover_block' and 'release_left' in steps:
        if 'grasp_right' not in steps or 'present_left' not in steps:
            raise ValueError('Handover requires presentation and receiving grasp before release')
        steps = steps.copy()
        if steps.index('grasp_right') > steps.index('release_left'):
            steps.remove('grasp_right')
            steps.insert(steps.index('release_left'), 'grasp_right')
        if steps.index('present_left') > steps.index('grasp_right'):
            raise ValueError('Block must be presented before the receiving grasp')
    return 'def play_once(self):\n' + ''.join(
        f'    self.move({SKILLS[task][step]})\n' for step in steps)


def generate(task, images, directory):
    from cv_homework import run_agent as agent
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt(task)},
                                             *[agent.image_part(path) for path in images]]}]
    agent.save(directory / 'generation_input.json', {
        'messages': agent.audited_messages(messages, images),
        'request': agent.request_settings('VLM', 'VLM_GENERATION_MAX_TOKENS', 512)})
    raw = agent.structured_call(messages, vision=True, token_env='VLM_GENERATION_MAX_TOKENS', default=512)
    (directory / 'generation_response.txt').write_text(raw)
    code = agent.canonical(compile_steps(task, agent.json_reply(raw)), directory)
    (directory / 'policy.py').write_text(code)
    return code
