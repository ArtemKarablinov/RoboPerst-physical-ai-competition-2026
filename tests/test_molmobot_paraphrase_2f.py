"""stage2-suite-v2 fix 2f: the close / open / next-to tests widened to paraphrases (fork-2's generalisation audit,
docs/generalisation-audit-20261110.md section 2).

- `ParaphraseTests`: the new phrasings route (and get the open speed) as their plain forms do; the old negatives stay
  negative.
- `BoardInvarianceTests`: on the 320 board prompts, the widened patterns give the same route under every rule and the
  same open test as the patterns they replace (copied here as `OLD_*`, from stage2-suite-v2 before 2f).
"""

import json
import re
import unittest
from pathlib import Path

from roboperst.molmobot import model as model_mod
from roboperst.molmobot import router

BOARD = Path('evals/lb-competition-v2-tasks.json')
OLD_OPEN_CLOSE = re.compile(r'\s*(open|close)\b', re.IGNORECASE)
OLD_CLOSE = re.compile(r'\s*close\b', re.IGNORECASE)
OLD_NEXT_TO = re.compile(r'\bnext\s+to\b', re.IGNORECASE)
OLD_OPEN = re.compile(r'\s*open\b', re.IGNORECASE)
CLOSE_RULES = ('close_next_to', 'close_next_to_flux', 'suite_flux', 'suite_flux_lab')


def old_route(task, rule):
    """`router.route` before 2f, for a MolmoSpaces / unknown session."""
    task = task or ''
    if rule in CLOSE_RULES:
        return router.RULE_TARGET[rule] if OLD_CLOSE.match(task) or OLD_NEXT_TO.search(task) else router.MOLMOBOT
    if OLD_OPEN_CLOSE.match(task) or (rule == 'open_close_next_to' and OLD_NEXT_TO.search(task)):
        return router.MOLMOACT2
    return router.MOLMOBOT


class ParaphraseTests(unittest.TestCase):
    CLOSE = ('close the drawer.', 'Close the oven', '  close it', 'Please close the drawer.', 'please Close the door',
             'Shut the drawer.', 'shut the fridge door', '"Close the microwave."', '- close the cabinet',
             'Push the drawer closed.', 'slide the door closed', 'push the left drawer until it is closed')
    NEXT_TO = ('Pick up the apple and place it next to the plate', 'put the mug next  to the bowl',
               'place the cup next-to the kettle', 'put the mug beside the bowl', 'Place it BESIDE the plate.')
    STAY = ('pick up the mug', 'Pick up the apple and place it on the plate', 'Pick up the cup and place it in the bowl',
            'place the mug nextto the bowl', 'move to the next shelf', 'pick up the mug next door', 'reclose',
            'go to the next table', 'opener on the table', '', 'contexts to the bowl', 'open the drawer.',
            'pick up the closed box', 'place the cup in the closed drawer', 'push the button', 'pick up the shutter',
            'pick up the cup besides', 'disclose the box', 'Pull the drawer open.', 'enclosed shelf')
    OPEN = ('open the drawer.', 'Open the tall dark refrigerator.', '  open the cabinet', 'OPEN the box',
            'Please open the drawer.', '"Open the oven."', 'Pull the drawer open.', 'pull open the drawer',
            'Slide the drawer open', 'slide open the cabinet door')
    NOT_OPEN = ('opener on the table', 'close the drawer.', 'pick up the egg.', 'reopen the box', '',
                'pick up the can opener.', 'place the cup in the open drawer.', 'pull the lever',
                'put the mug on the open shelf', 'slide the box to the opening', 'Push the drawer closed.')

    def test_close_and_next_to_go_to_the_rule_target(self):
        for rule in CLOSE_RULES:
            for task in self.CLOSE + self.NEXT_TO:
                self.assertEqual(router.route(task, rule), router.RULE_TARGET[rule], (rule, task))
                self.assertEqual(router.route(task, rule, 'molmo_spaces'), router.RULE_TARGET[rule], (rule, task))

    def test_other_prompts_stay_on_molmobot(self):
        # r6: `suite_flux_lab` routes by task family (lab_rule); its own tests cover these prompts' families
        for rule in (r for r in CLOSE_RULES if r != 'suite_flux_lab'):
            for task in self.STAY:
                self.assertEqual(router.route(task, rule, 'unknown'), router.MOLMOBOT, (rule, task))

    def test_open_prompts(self):
        for task in self.OPEN:
            self.assertTrue(model_mod.is_open_prompt(task), task)
        for task in self.NOT_OPEN:
            self.assertFalse(model_mod.is_open_prompt(task), task)

    def test_no_prompt_is_both_a_pure_pick_and_an_open(self):
        for task in self.OPEN + self.NOT_OPEN + self.STAY + self.CLOSE + self.NEXT_TO:
            self.assertFalse(model_mod.is_pure_pick(task) and model_mod.is_open_prompt(task), task)

    def test_stage1_rules_keep_their_patterns(self):
        """`open_close` and `open_close_next_to` are not widened."""
        for task in ('Shut the drawer.', 'Please close the drawer.', 'put the mug beside the bowl',
                     'place the cup next-to the kettle', 'Push the drawer closed.', 'Pull the drawer open.'):
            for rule in ('open_close', 'open_close_next_to'):
                self.assertEqual(router.route(task, rule), old_route(task, rule), (rule, task))
                self.assertEqual(router.route(task, rule), router.MOLMOBOT, (rule, task))

    def test_robolab_and_robot_still_go_to_flux(self):
        for task in self.STAY + self.OPEN:
            for suite in ('robolab', 'robot'):
                self.assertEqual(router.route(task, 'suite_flux', suite), router.FLUX3, (suite, task))


class BoardInvarianceTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [e['task'] for e in json.loads(BOARD.read_text())['episodes']]

    def test_board_has_320_prompts(self):
        self.assertEqual(len(self.tasks), 320)

    def test_no_board_prompt_changes_route(self):
        for rule in sorted(router.ROUTE_RULES):
            for task in self.tasks:
                self.assertEqual(router.route(task, rule), old_route(task, rule), (rule, task))

    def test_no_board_prompt_changes_open_test(self):
        for task in self.tasks:
            self.assertEqual(model_mod.is_open_prompt(task), bool(OLD_OPEN.match(task)), task)
        self.assertGreater(sum(map(model_mod.is_open_prompt, self.tasks)), 0)


if __name__ == '__main__':
    unittest.main()
