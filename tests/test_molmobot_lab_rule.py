"""Tests of roboperst.molmobot.lab_rule (r6 stage copy of roboperst.routing.lab_rule) (fork-2, 27 Nov 2026) on every prompt of our own run 4cf929fc7663b4b6."""
import json
import unittest
from pathlib import Path

from roboperst.molmobot.lab_rule import CLOSE, FLUX, MOLMOBOT, lab_route

FIX = json.loads((Path(__file__).parent / 'fixtures' / 'lab_rule_prompts_4cf929.json').read_text())['rows']


class LabRuleTest(unittest.TestCase):
    def test_every_prompt_of_the_run_routes_as_labelled(self):
        bad = [(r['eval'], r['prompt'], lab_route(r['prompt'])[0], r['expected'])
               for r in FIX if lab_route(r['prompt'])[0] != r['expected']]
        self.assertEqual(bad, [])

    def test_no_stage2_pick_or_pick_place_leaves_molmobot(self):
        rows = [r for r in FIX if r['eval'] == 'molmo.stage_2' and r['prompt'].lower().startswith('pick up')
                and 'next to' not in r['prompt'].lower()]
        self.assertEqual(len(rows), 39)  # 39 of the 50 stage_2 prompts
        self.assertEqual([r['prompt'] for r in rows if lab_route(r['prompt'])[0] != MOLMOBOT], [])

    def test_close_and_open(self):
        self.assertEqual(lab_route('close the drawer.')[0], CLOSE)
        self.assertEqual(lab_route('Please shut the oven')[0], CLOSE)
        self.assertEqual(lab_route('open the wooden table.')[0], MOLMOBOT)
        # "close" / "open" inside a drawer task is not a close / open prompt
        self.assertEqual(lab_route('Put the screwdriver in the drawer and close it'), (FLUX, 'drawer'))
        self.assertEqual(lab_route('Put the fork inside the open drawer'), (FLUX, 'drawer'))
        # open paraphrases that end on "open" stay with the open route (fork-1's r6 question, 27 Nov)
        self.assertEqual(lab_route('Pull the drawer open.'), (MOLMOBOT, 'open'))
        self.assertEqual(lab_route('slide the cabinet door open'), (MOLMOBOT, 'open'))
        self.assertEqual(lab_route('push the button'), (FLUX, 'move'))

    def test_families(self):
        cases = {
            'Remove the cube from the basket': 'removal',
            'Take the mugs off the shelf': 'removal',
            'Put the two measuring cups outside of the plate': 'removal',
            'Place the cube on the table': 'table_target',
            'Move the mug to the left': 'move',
            'Stand the jug upright': 'reorient',
            'Turn the marker to the right': 'reorient',
            'Put the marker beside the mug': 'relation',
            'pick up the egg and place it next to the bowl': 'relation',
            'Stack the cups': 'multi_step',
            'Remove the lid from the pan': 'removal',
        }
        for prompt, family in cases.items():
            self.assertEqual(lab_route(prompt), (FLUX, family), prompt)

    def test_receptacle_paraphrases_stay_molmobot(self):
        for p in ('pick up the spoon and place it on the rustic clay bowl.', 'Put the cube in the bowl',
                  'Pick up the blue birthday card with fox and rabbit and place it in or on the green ashtray',
                  'Put the bottle on top of the book', 'pick up the cream candle.', 'Put the lizard away in the bin'):
            self.assertEqual(lab_route(p)[0], MOLMOBOT, p)

    def test_empty_and_none(self):
        self.assertEqual(lab_route('')[0], MOLMOBOT)
        self.assertEqual(lab_route(None)[0], MOLMOBOT)


if __name__ == '__main__':
    unittest.main()


# -- r6: the router's `suite_flux_lab` rule (fork-1, 27 Nov) ---------------------------------------------------------
from roboperst.molmobot import router  # noqa: E402

ROUTED = {MOLMOBOT: router.MOLMOBOT, FLUX: router.FLUX3, CLOSE: router.FLUX3}  # close: the rule's target, FLUX


class RouterLabRuleTest(unittest.TestCase):
    def test_molmo_spaces_sessions_follow_the_lab_rule(self):
        for r in FIX:
            for suite in ('molmo_spaces', 'unknown', None):
                self.assertEqual(router.route(r['prompt'], 'suite_flux_lab', suite), ROUTED[r['expected']],
                                 (r['eval'], r['prompt'], suite))

    def test_robolab_and_robot_sessions_go_to_flux(self):
        for r in FIX:
            for suite in ('robolab', 'robot'):
                self.assertEqual(router.route(r['prompt'], 'suite_flux_lab', suite), router.FLUX3)

    def test_suite_flux_is_unchanged(self):
        for r in FIX:
            want = router.FLUX3 if (router._CLOSE.search(r['prompt']) or router._NEXT_TO.search(r['prompt'])) \
                else router.MOLMOBOT
            self.assertEqual(router.route(r['prompt'], 'suite_flux', 'molmo_spaces'), want)

    def test_the_close_pattern_is_the_routers(self):
        from roboperst.molmobot import lab_rule
        self.assertEqual(lab_rule._CLOSE.pattern, router._CLOSE.pattern)

    def test_guard_command_uses_the_lab_rule(self):
        kw = router.COMMANDS['droid_flux_suite_guard'].kwargs['model'].kwargs
        self.assertEqual(kw['route_rule'], 'suite_flux_lab')
        self.assertEqual(router.COMMANDS['droid_flux_suite'].kwargs['model'].kwargs['route_rule'], 'suite_flux')

    def test_preload_takes_the_lab_prompts_that_go_to_flux(self):
        warm = str(Path(router.__file__).parent / 'warm_tasks.json')
        base = router.flux_warm_prompts(warm, 'suite_flux_lab', router.PACKAGED_WARM_TASKS_ROBOLAB)
        full = router.flux_warm_prompts(warm, 'suite_flux_lab', router.PACKAGED_WARM_TASKS_ROBOLAB,
                                        warm_tasks_lab=router.PACKAGED_WARM_TASKS_LAB)
        lab_flux = {r['prompt'] for r in FIX if r['eval'] == 'molmo.lab_v5' and r['expected'] in (FLUX, CLOSE)}
        self.assertTrue(lab_flux <= set(full))
        self.assertLessEqual(len(full), router.FLUX_WARM_CAPTION_CAP)
        self.assertEqual(full[:len(base)], base)
