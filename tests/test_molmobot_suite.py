"""Stage-2 suite detection (`roboperst.molmobot.suite`), the `suite_flux` rule and the `droid_flux_suite` command."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from positronic import keys
from positronic.vendors import flux3_action
from positronic.vendors.flux3_action import codecs as flux_codecs

from roboperst import molmobot as mb
from roboperst.molmobot import router, suite
from test_molmobot_router import FakeModel

RULE = 'suite_flux'
ROBOLAB_HW = (360, 640)  # RoboLab 720 x 1280 after the client's 640 x 640 bound
MOLMO_HW = (352, 624)
RL_DESC = 'remote.robolab.droid'
MS_DESC = 'remote.molmo_spaces.droid'
WARM_ROBOLAB = Path(suite.__file__).with_name('warm_tasks_robolab.json')


def obs(hw=MOLMO_HW, exteriors=2, descriptor=None, task='pick up the mug'):
    """A request as the server receives it: exterior 10, exterior_2 20, wrist 30."""
    h, w = hw
    o = {
        keys.EXTERIOR_IMAGE: np.full((h, w, 3), 10, np.uint8),
        keys.WRIST_IMAGE: np.full((h, w, 3), 30, np.uint8),
        keys.JOINTS: np.arange(7, dtype=np.float32) / 10,
        keys.GRIP: np.array([0.5], np.float32),
        keys.TASK: task,
    }
    if exteriors == 2:
        o[keys.EXTERIOR_IMAGE_2] = np.full((h, w, 3), 20, np.uint8)
    if descriptor is not None:
        o[suite.DESCRIPTOR] = descriptor
    return o


class DetectSuiteTests(unittest.TestCase):
    def check(self, inputs, expected, evidence_prefix):
        got, evidence = suite.detect_suite(inputs)
        self.assertEqual(got, expected, evidence)
        self.assertTrue(evidence.startswith(evidence_prefix), evidence)

    def test_descriptor_key_matches_positronic(self):
        self.assertEqual(suite.DESCRIPTOR, 'descriptor')

    def test_molmo_spaces(self):
        self.check(obs(MOLMO_HW, 2, MS_DESC), suite.MOLMO_SPACES, 'descriptor=')
        self.check(obs(MOLMO_HW, 2), suite.MOLMO_SPACES, f'{keys.EXTERIOR_IMAGE}=352x624')

    def test_robolab_one_exterior(self):
        """RoboLab with `WRIST_LEFT` / `WRIST_RIGHT`: one exterior."""
        self.check(obs(ROBOLAB_HW, 1, RL_DESC), suite.ROBOLAB, 'descriptor=')
        self.check(obs(ROBOLAB_HW, 1), suite.ROBOLAB, f'{keys.EXTERIOR_IMAGE}=360x640')

    def test_robolab_two_exteriors(self):
        """RoboLab with positronic's default `WRIST_LEFT_RIGHT`: two exteriors, the MolmoSpaces count."""
        self.check(obs(ROBOLAB_HW, 2, RL_DESC), suite.ROBOLAB, 'descriptor=')
        self.check(obs(ROBOLAB_HW, 2), suite.ROBOLAB, f'{keys.EXTERIOR_IMAGE}=360x640')

    def test_raw_robolab_frames(self):
        self.check(obs((720, 1280), 2), suite.ROBOLAB, f'{keys.EXTERIOR_IMAGE}=720x1280')

    def test_descriptor_wins_over_frames(self):
        self.check(obs(MOLMO_HW, 2, RL_DESC), suite.ROBOLAB, 'descriptor=')
        self.check(obs(ROBOLAB_HW, 1, MS_DESC), suite.MOLMO_SPACES, 'descriptor=')

    def test_descriptor_naming_neither_simulator_is_robot(self):
        """stage2-suite-v2 fix 2d (suite-v1 let these fall through to the frame shape)."""
        for desc in ('remote.other.droid', 'droid', 'franka.fr3.real', 12, {'name': 'fr3'}):
            for hw in (ROBOLAB_HW, (480, 640)):
                for n in (1, 2):
                    self.check(obs(hw, n, desc), suite.ROBOT, 'descriptor=')
        self.check({keys.EXTERIOR_IMAGE: None, suite.DESCRIPTOR: 'franka.fr3.real'}, suite.ROBOT, 'descriptor=')

    def test_guard_molmo_spaces_frames_under_an_unrecognised_descriptor(self):
        """Guard (coordinator, 10 Nov): (352, 624) frames mean MolmoSpaces whatever the descriptor says, unless it names
        a simulator."""
        for desc in ('remote.other.droid', 'droid', 'remote.molmo-spaces.droid', 'franka.fr3.real', 12, {'n': 1}):
            for n in (1, 2):
                self.check(obs(MOLMO_HW, n, desc), suite.MOLMO_SPACES, f'{keys.EXTERIOR_IMAGE}=352x624 (descriptor=')
        # Any one of the three frames is enough, in the frame-shape order.
        for key in (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE_2):
            o = obs((480, 640), 2, 'droid')
            o[key] = np.zeros((*MOLMO_HW, 3), np.uint8)
            self.check(o, suite.MOLMO_SPACES, f'{key}=352x624 (descriptor=droid names neither simulator)')
        # A descriptor naming a simulator still wins over the frames.
        self.check(obs(MOLMO_HW, 2, RL_DESC), suite.ROBOLAB, 'descriptor=')
        self.check(obs(MOLMO_HW, 2, MS_DESC), suite.MOLMO_SPACES, 'descriptor=')

    def test_non_string_descriptor_naming_a_simulator(self):
        self.check(obs(ROBOLAB_HW, 2, {'name': RL_DESC}), suite.ROBOLAB, 'descriptor=')
        self.check(obs(MOLMO_HW, 2, [MS_DESC]), suite.MOLMO_SPACES, 'descriptor=')

    def test_blank_descriptor_is_absent(self):
        for desc in ('', '   ', None):
            self.check(obs(ROBOLAB_HW, 2, desc), suite.ROBOLAB, f'{keys.EXTERIOR_IMAGE}=360x640')
            self.check(obs(MOLMO_HW, 2, desc), suite.MOLMO_SPACES, f'{keys.EXTERIOR_IMAGE}=352x624')

    def test_no_descriptor_and_unlisted_frames_stay_molmo_spaces(self):
        """No descriptor, a frame size not in `FRAME_SHAPES`, two exteriors: MolmoSpaces (the stage-1 routing)."""
        for hw in ((480, 640), (240, 320), (352, 640)):
            self.assertNotIn(hw, suite.FRAME_SHAPES)
            self.check(obs(hw, 2), suite.MOLMO_SPACES, 'cameras=2')

    def test_wrist_shape_when_exterior_is_missing(self):
        o = obs(ROBOLAB_HW, 1)
        del o[keys.EXTERIOR_IMAGE]
        self.check(o, suite.ROBOLAB, f'{keys.WRIST_IMAGE}=360x640')

    def test_camera_count_is_the_last_resort(self):
        self.check(obs((48, 64), 1), suite.ROBOLAB, 'cameras=1')
        self.check(obs((48, 64), 2), suite.MOLMO_SPACES, 'cameras=2')

    def test_unknown(self):
        self.assertEqual(suite.detect_suite({keys.TASK: 'x'}), (suite.UNKNOWN, 'no evidence'))

    def test_tag_codec(self):
        tag = suite.SuiteTagCodec()
        out = tag.encode(obs(ROBOLAB_HW, 2, RL_DESC))
        self.assertEqual(set(out), {mb.SUITE, mb.SUITE_EVIDENCE, mb.SUITE_INPUTS})
        self.assertEqual((out[mb.SUITE], out[mb.SUITE_EVIDENCE]), (suite.ROBOLAB, f'descriptor={RL_DESC}'))
        self.assertEqual(tag.meta, {})

    def test_describe_inputs(self):
        text = suite.describe_inputs(obs(ROBOLAB_HW, 2, RL_DESC))
        self.assertIn(f"descriptor='{RL_DESC}'", text)
        self.assertIn(f'frames=[{keys.EXTERIOR_IMAGE}=360x640,{keys.EXTERIOR_IMAGE_2}=360x640,'
                      f'{keys.WRIST_IMAGE}=360x640]', text)
        self.assertIn('keys=[', text)
        self.assertIn(suite.DESCRIPTOR, text.split('keys=')[1])
        bare = suite.describe_inputs(obs(MOLMO_HW, 1))
        self.assertIn('descriptor=None', bare)
        self.assertIn(f'frames=[{keys.EXTERIOR_IMAGE}=352x624,{keys.WRIST_IMAGE}=352x624]', bare)
        self.assertNotIn('pick', bare)  # key names only, never values such as the instruction


class SuiteRuleTests(unittest.TestCase):
    def test_robolab_goes_to_flux(self):
        for task in ('pick up the mug', 'open the drawer', 'close the drawer', ''):
            self.assertEqual(router.route(task, RULE, suite.ROBOLAB), router.FLUX3, task)

    def test_molmo_spaces_and_unknown_as_close_next_to_flux(self):
        tasks = [e['task'] for e in json.loads(Path('evals/lb-competition-v2-tasks.json').read_text())['episodes']]
        for s in (suite.MOLMO_SPACES, suite.UNKNOWN, None):
            for t in tasks:
                self.assertEqual(router.route(t, RULE, s), router.route(t, 'close_next_to_flux'), (s, t))

    def test_other_rules_ignore_the_suite(self):
        for rule in ('close_next_to', 'close_next_to_flux', 'open_close'):
            self.assertEqual(router.route('pick up the mug', rule, suite.ROBOLAB), router.MOLMOBOT, rule)

    def test_needs_molmobot_and_flux(self):
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.MOLMOACT2: FakeModel('b')}, route_rule=RULE)
        router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.FLUX3: FakeModel('b')}, route_rule=RULE)


class RobotSuiteTests(unittest.TestCase):
    """fix 2d: a `robot` session goes to FLUX for every prompt, at 1.0x, with both exteriors, and is logged."""

    ROBOT_DESC = 'franka.fr3.real'

    def test_suites(self):
        self.assertEqual(suite.SUITES, (suite.ROBOLAB, suite.MOLMO_SPACES, suite.ROBOT, suite.UNKNOWN))
        self.assertEqual(suite.BOTH_EXTERIORS, (suite.ROBOLAB, suite.ROBOT))

    def test_every_prompt_goes_to_flux(self):
        tasks = [e['task'] for e in json.loads(Path('evals/lb-competition-v2-tasks.json').read_text())['episodes']]
        tasks += [e['task'] for e in json.loads(WARM_ROBOLAB.read_text())['episodes']]
        tasks += ['', 'open the drawer', 'pick up the mug', 'wave hello']
        for t in tasks:
            self.assertEqual(router.route(t, RULE, suite.ROBOT), router.FLUX3, t)

    def test_other_rules_ignore_robot(self):
        for rule in ('close_next_to', 'close_next_to_flux', 'open_close'):
            self.assertEqual(router.route('pick up the mug', rule, suite.ROBOT), router.MOLMOBOT, rule)

    def encode(self, o):
        return router.droid_flux_suite.instantiate().codec.encode(o)

    def center(self, o, field):
        w, h = flux_codecs.VIEW_SIZE
        return int(np.asarray(o[field])[h // 2, w // 2, 0])

    def test_guarded_molmo_spaces_frames_are_not_robot(self):
        o = self.encode(obs(MOLMO_HW, 2, self.ROBOT_DESC))
        self.assertEqual(o[mb.SUITE], suite.MOLMO_SPACES)
        self.assertEqual(router.route('pick up the mug', RULE, o[mb.SUITE]), router.MOLMOBOT)

    def test_two_exteriors_are_both_sent(self):
        for hw in (ROBOLAB_HW, (480, 640)):
            o = self.encode(obs(hw, 2, self.ROBOT_DESC))
            self.assertEqual(o[mb.SUITE], suite.ROBOT)
            self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_1), 10, hw)
            self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 20, hw)
            self.assertEqual(self.center(o, flux3_action.WRIST_IMAGE), 30, hw)

    def test_robot_matches_the_vendor_3cam_codec(self):
        raw = obs((480, 640), 2, self.ROBOT_DESC)
        o, stock = self.encode(raw), flux_codecs.droid_3cam.instantiate().encode(raw)
        for k in router.FLUX_FIELDS:
            if isinstance(stock[k], str):
                self.assertEqual(o[k], stock[k], k)
            else:
                np.testing.assert_array_equal(np.asarray(o[k]), np.asarray(stock[k]), err_msg=k)

    def test_one_exterior_is_duplicated(self):
        o = self.encode(obs((480, 640), 1, self.ROBOT_DESC))
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_1), 10)
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 10)

    def test_sessions_never_reach_molmobot_and_are_logged(self):
        """MolmoBot is the only model with `play_speed`; a robot session never calls it, so it plays at 1.0x."""
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)}, route_rule=RULE)
        codec = router.droid_flux_suite.instantiate().codec
        with self.assertLogs(router.logger, 'INFO') as logs:
            for i, task in enumerate(('pick up the mug', 'put the apple in the bowl', 'open the drawer')):
                for _ in range(3):
                    model(codec.encode(obs((480, 640), 2, self.ROBOT_DESC, task=task)), session_id=f'r{i}')
        self.assertEqual(model.calls, {router.MOLMOBOT: 0, router.FLUX3: 9})
        text = '\n'.join(logs.output)
        self.assertIn(f'Session r0 -> {router.FLUX3} suite=robot evidence=descriptor={self.ROBOT_DESC}', text)
        self.assertIn(f"descriptor='{self.ROBOT_DESC}' frames=[{keys.EXTERIOR_IMAGE}=480x640,"
                      f"{keys.EXTERIOR_IMAGE_2}=480x640,{keys.WRIST_IMAGE}=480x640]", text)

    def test_no_descriptor_unlisted_frames_route_as_molmo_spaces(self):
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)}, route_rule=RULE)
        codec = router.droid_flux_suite.instantiate().codec
        model(codec.encode(obs((480, 640), 2, task='pick up the mug')), session_id='a')
        model(codec.encode(obs((480, 640), 2, task='close the drawer')), session_id='b')
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.FLUX3: 1})
        o = codec.encode(obs((480, 640), 2))
        self.assertEqual(o[mb.SUITE], suite.MOLMO_SPACES)
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 10)  # one exterior, as droid_flux


class SuiteCodecTests(unittest.TestCase):
    def encode(self, o):
        return router.droid_flux_suite.instantiate().codec.encode(o)

    def center(self, o, field):
        w, h = flux_codecs.VIEW_SIZE
        a = np.asarray(o[field])
        self.assertEqual(a.shape, (h, w, 3), field)
        return int(a[h // 2, w // 2, 0])

    def test_robolab_two_exteriors_sends_both(self):
        """Left shoulder (`image.exterior`) -> exterior_1, right shoulder (`image.exterior_2`) -> exterior_2."""
        for desc in (RL_DESC, None):
            o = self.encode(obs(ROBOLAB_HW, 2, desc))
            self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_1), 10)
            self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 20)
            self.assertEqual(self.center(o, flux3_action.WRIST_IMAGE), 30)
            self.assertEqual(o[mb.SUITE], suite.ROBOLAB)

    def test_robolab_matches_the_vendor_3cam_codec(self):
        raw = obs(ROBOLAB_HW, 2)
        o, stock = self.encode(raw), flux_codecs.droid_3cam.instantiate().encode(raw)
        for k in router.FLUX_FIELDS:
            if isinstance(stock[k], str):
                self.assertEqual(o[k], stock[k], k)
            else:
                np.testing.assert_array_equal(np.asarray(o[k]), np.asarray(stock[k]), err_msg=k)

    def test_robolab_one_exterior_duplicates_it(self):
        o = self.encode(obs(ROBOLAB_HW, 1, RL_DESC))
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_1), 10)
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 10)
        self.assertEqual(o[mb.SUITE], suite.ROBOLAB)

    def test_molmo_spaces_duplicates_the_exterior_as_droid_flux(self):
        raw = obs(MOLMO_HW, 2, MS_DESC)
        o = self.encode(raw)
        stock = router.droid_flux.instantiate().codec.encode(raw)
        self.assertEqual(self.center(o, flux3_action.EXTERIOR_IMAGE_2), 10)
        for k in (*router.FLUX_FIELDS, mb.EXO_IMAGE, mb.WRIST_IMAGE, mb.STATE, mb.TASK):
            if isinstance(stock[k], str):
                self.assertEqual(o[k], stock[k], k)
            else:
                np.testing.assert_array_equal(np.asarray(o[k]), np.asarray(stock[k]), err_msg=k)
        self.assertEqual((o[mb.SUITE], o[mb.SUITE_EVIDENCE]), (suite.MOLMO_SPACES, f'descriptor={MS_DESC}'))

    def test_meta_matches_droid_flux(self):
        self.assertEqual(router.droid_flux_suite.instantiate().meta(), router.droid_flux.instantiate().meta())

    def test_command(self):
        self.assertEqual(router.COMMANDS['droid_flux_suite'].kwargs['model'].kwargs['route_rule'], RULE)


class SuiteRouterTests(unittest.TestCase):
    def test_sessions_route_by_suite_and_log_it(self):
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)}, route_rule=RULE)
        codec = router.droid_flux_suite.instantiate().codec
        with self.assertLogs(router.logger, 'INFO') as logs:
            model(codec.encode(obs(ROBOLAB_HW, 2, RL_DESC)), session_id='rl')
            model(codec.encode(obs(MOLMO_HW, 2, MS_DESC)), session_id='ms')
            model(codec.encode(obs(MOLMO_HW, 2, MS_DESC, task='close the drawer')), session_id='mc')
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.FLUX3: 2})
        text = '\n'.join(logs.output)
        self.assertIn(f'Session rl -> {router.FLUX3} suite=robolab evidence=descriptor={RL_DESC}', text)
        self.assertIn(f'Session ms -> {router.MOLMOBOT} suite=molmo_spaces', text)
        self.assertIn(f"descriptor='{MS_DESC}' frames=[{keys.EXTERIOR_IMAGE}=352x624", text)


class PromptModel:
    """Records the prompt and session of each call, and ended sessions."""

    def __init__(self):
        self.seen = []

    def __call__(self, o, *, session_id):
        self.seen.append((o['prompt'], session_id))
        return [{}]

    def end_session(self, session_id):
        self.seen.append(('end', session_id))


class WarmTests(unittest.TestCase):
    def test_robolab_warm_list(self):
        data = json.loads(WARM_ROBOLAB.read_text())
        tasks = [e['task'] for e in data['episodes']]
        self.assertEqual(len(tasks), 115)
        self.assertEqual(len(set(tasks)), 115)
        self.assertIn('d5cfc4c386b99723c10700b0ee49da37fdc6ffcc', data['source'])
        self.assertLess(len(tasks), router.FLUX_WARM_CAPTION_CAP)
        self.assertLess(router.FLUX_WARM_CAPTION_CAP, router.FLUX_CAPTION_CACHE)

    def write(self, tasks):
        f = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
        json.dump(tasks, f)
        f.close()
        self.addCleanup(Path(f.name).unlink)
        return f.name

    def test_prompts_dedupe_and_route(self):
        ms = self.write(['close the drawer', 'pick up the mug', 'close the drawer'])
        rl = self.write(['pick up the mug', 'close the drawer', 'put the bowl in the bin'])
        self.assertEqual(router.flux_warm_prompts(ms, RULE, rl),
                         ['close the drawer', 'pick up the mug', 'put the bowl in the bin'])
        self.assertEqual(router.flux_warm_prompts(ms, RULE), ['close the drawer'])
        self.assertEqual(router.flux_warm_prompts(ms, 'close_next_to_flux', rl), ['close the drawer'])

    def test_prompts_are_capped(self):
        rl = self.write([f'pick up object {i}' for i in range(300)])
        with self.assertLogs(router.logger, 'WARNING'):
            prompts = router.flux_warm_prompts(None, RULE, rl)
        self.assertEqual(prompts, [f'pick up object {i}' for i in range(router.FLUX_WARM_CAPTION_CAP)])

    def test_real_lists_fit_under_the_cap(self):
        ms = str(WARM_ROBOLAB.with_name('warm_tasks.json'))
        prompts = router.flux_warm_prompts(ms, RULE, str(WARM_ROBOLAB))
        self.assertLessEqual(len(prompts), router.FLUX_WARM_CAPTION_CAP)
        self.assertGreaterEqual(len(prompts), 115)

    def test_warm_calls_flux_once_per_prompt(self):
        rl = self.write(['pick up the mug', 'pick up the mug', 'open the box'])
        flux = PromptModel()
        with mock.patch('positronic.vendors.flux3_action.server._warm_observation', return_value={}):
            router.warm_flux_route(flux, None, RULE, rl)
        self.assertEqual(flux.seen, [('pick up the mug', 'warm-flux'), ('open the box', 'warm-flux'),
                                     ('end', 'warm-flux')])

    def test_factory_passes_the_robolab_list_only_under_suite_flux(self):
        for rule, expected in ((RULE, 'rl.json'), ('close_next_to_flux', None)):
            with mock.patch.object(router, '_load_molmobot', return_value=FakeModel('molmobot')), \
                    mock.patch.object(router, 'start_flux_backend', return_value=('proc',)), \
                    mock.patch.object(router, 'finish_flux_backend', return_value=FakeModel('flux3')), \
                    mock.patch.object(router, 'warm_flux_route') as warm:
                router.router_model.override(route_rule=rule, flux_warm_routed=True,
                                             warm_tasks_robolab='rl.json').instantiate()
            warm.assert_called_once()
            self.assertEqual(warm.call_args.args[2:], (rule, expected), rule)

    def test_factory_does_not_warm_by_default(self):
        with mock.patch.object(router, '_load_molmobot', return_value=FakeModel('molmobot')), \
                mock.patch.object(router, 'start_flux_backend', return_value=('proc',)), \
                mock.patch.object(router, 'finish_flux_backend', return_value=FakeModel('flux3')), \
                mock.patch.object(router, 'warm_flux_route') as warm:
            router.router_model.override(route_rule=RULE, warm_tasks_robolab='rl.json').instantiate()
        warm.assert_not_called()


if __name__ == '__main__':
    unittest.main()
