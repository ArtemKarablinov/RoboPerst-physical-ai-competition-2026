"""The `close_next_to_flux` rule and the `droid_flux` command (stage-2 prototype): MolmoBot + FLUX 3 Action."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from positronic.vendors import flux3_action, molmoact2
from positronic.vendors.flux3_action import codecs as flux_codecs

from roboperst import molmobot as mb
from roboperst.molmobot import router
from test_molmobot_router import FakeModel, raw_obs

RULE = 'close_next_to_flux'


class KeyModel(FakeModel):
    """Records the keys of each observation it gets."""

    def __init__(self, name):
        super().__init__(name)
        self.keys = []

    def __call__(self, obs, *, session_id):
        self.keys.append(set(obs))
        return [{'model': self.name}]


class FluxRuleTests(unittest.TestCase):
    def test_close_and_next_to_go_to_flux(self):
        for task in ('close the drawer', 'Close the fridge.', 'pick up the mug and place it next to the bowl'):
            self.assertEqual(router.route(task, RULE), router.FLUX3, task)

    def test_open_pick_place_and_unknown_go_to_molmobot(self):
        for task in ('open the drawer', 'pick up the mug', 'place the apple on the plate', 'reclose', '',
                     'move to the next shelf'):
            self.assertEqual(router.route(task, RULE), router.MOLMOBOT, task)

    def test_same_split_as_close_next_to(self):
        episodes = json.loads(Path('evals/lb-competition-v2-tasks.json').read_text())['episodes']
        for e in episodes:
            v36 = router.route(e['task'], 'close_next_to')
            flux = router.route(e['task'], RULE)
            self.assertEqual(v36 == router.MOLMOBOT, flux == router.MOLMOBOT, e['task'])
        n = sum(router.route(e['task'], RULE) == router.FLUX3 for e in episodes)
        self.assertGreater(n, 0)

    def test_needs_molmobot_and_flux(self):
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.MOLMOACT2: FakeModel('b')}, route_rule=RULE)
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: FakeModel('a')}, route_rule=RULE)
        router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.FLUX3: FakeModel('b')}, route_rule=RULE)

    def test_other_rules_still_need_molmoact2(self):
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.FLUX3: FakeModel('b')},
                               route_rule='close_next_to')


class FluxRouteTests(unittest.TestCase):
    def test_fields_match_the_vendor_package(self):
        self.assertEqual(router.FLUX_FIELDS, (
            flux3_action.JOINT_POSITION, flux3_action.GRIPPER_POSITION, flux3_action.WRIST_IMAGE,
            flux3_action.EXTERIOR_IMAGE_1, flux3_action.EXTERIOR_IMAGE_2, flux3_action.PROMPT))

    def test_router_sends_only_flux_fields_to_flux(self):
        bot, flux = KeyModel('molmobot'), KeyModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)}, route_rule=RULE)
        codec = router.droid_flux.instantiate().codec
        model(codec.encode(raw_obs('close the drawer')), session_id='c')
        model(codec.encode(raw_obs('pick up the mug')), session_id='p')
        self.assertEqual(flux.keys, [set(router.FLUX_FIELDS)])
        self.assertEqual(len(bot.keys), 1)
        self.assertIn(mb.TASK, bot.keys[0])
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.FLUX3: 1})

    def test_end_session_meta_and_close_are_delegated(self):
        flux = FakeModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: FakeModel('molmobot'), router.FLUX3: router.FluxRoute(flux)},
                                   route_rule=RULE)
        model(router.droid_flux.instantiate().codec.encode(raw_obs('close the oven')), session_id='s')
        model.end_session('s')
        self.assertEqual(flux.ended, ['s'])
        meta = model.meta()
        self.assertEqual(meta['checkpoint_id'], 'router(molmobot-ckpt+flux3-ckpt)')
        self.assertEqual(meta['route_rule'], router.ROUTE_RULES[RULE])
        model.close()
        self.assertTrue(flux.closed)


class FluxCodecTests(unittest.TestCase):
    def encode(self, task='close the drawer'):
        return router.droid_flux.instantiate().codec.encode(raw_obs(task))

    def test_molmobot_and_flux_keys_no_molmoact2(self):
        obs = self.encode()
        for k in (mb.EXO_IMAGE, mb.WRIST_IMAGE, mb.STATE, mb.TASK, *router.FLUX_FIELDS):
            self.assertIn(k, obs)
        for k in (molmoact2.IMAGES, molmoact2.STATE, molmoact2.TASK):
            self.assertNotIn(k, obs)
        self.assertEqual(obs[mb.TASK], 'close the drawer')
        self.assertEqual(obs[flux3_action.PROMPT], 'close the drawer')

    def test_flux_branch_matches_the_vendor_droid_codec(self):
        obs = self.encode()
        stock = flux_codecs.droid.instantiate().encode(raw_obs('close the drawer'))
        self.assertEqual(set(stock), set(router.FLUX_FIELDS))
        for k in router.FLUX_FIELDS:
            if isinstance(stock[k], str):
                self.assertEqual(obs[k], stock[k], k)
            else:
                np.testing.assert_array_equal(np.asarray(obs[k]), np.asarray(stock[k]), err_msg=k)
        w, h = flux_codecs.VIEW_SIZE
        self.assertEqual(np.asarray(obs[flux3_action.WRIST_IMAGE]).shape, (h, w, 3))
        # One exterior view (EXTERIOR_IMAGE, value 10) in both exterior slots, as FLUX `droid` does.
        self.assertEqual(int(np.asarray(obs[flux3_action.EXTERIOR_IMAGE_1])[h // 2, w // 2, 0]), 10)
        self.assertEqual(int(np.asarray(obs[flux3_action.EXTERIOR_IMAGE_2])[h // 2, w // 2, 0]), 10)

    def test_meta_matches_the_v36_droid_pipeline(self):
        self.assertEqual(router.droid_flux.instantiate().meta(), router.droid.instantiate().meta())

    def test_command_uses_the_flux_rule(self):
        self.assertIn('droid_flux', router.COMMANDS)


class FluxFactoryTests(unittest.TestCase):
    """`router_model` under the flux rule, with the loaders patched (no weights, no backend)."""

    def build(self, **kw):
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        order = []
        with mock.patch.object(router, '_load_molmobot', side_effect=lambda *a: order.append('bot') or bot), \
                mock.patch.object(router, 'start_flux_backend',
                                  side_effect=lambda *a: order.append(('start', a)) or ('proc',)), \
                mock.patch.object(router, 'finish_flux_backend',
                                  side_effect=lambda *a: order.append(('finish', a)) or flux), \
                mock.patch.object(router, 'close_flux_backend') as close:
            model = router.router_model.override(route_rule=RULE, **kw).instantiate()
        return model, bot, flux, order, close

    def test_backend_starts_before_molmobot_and_no_molmoact2(self):
        model, bot, flux, order, close = self.build(flux_subfolder='variants/sd-fp8r', flux_revision='abc')
        self.assertEqual(order[0][0], 'start')
        self.assertEqual(order[0][1][3:], ('variants/sd-fp8r', 9000))
        self.assertEqual(order[0][1][2], 'abc')
        self.assertEqual(order[1], 'bot')
        self.assertEqual(order[2], ('finish', ('proc',)))
        self.assertIsInstance(model, router.RouterModel)
        self.assertIsInstance(model._models[router.FLUX3], router.FluxRoute)
        self.assertIs(model._models[router.MOLMOBOT], bot)
        self.assertNotIn(router.MOLMOACT2, model._models)
        close.assert_not_called()

    def test_flux_call_timeout_is_set_once_after_the_warm_up(self):
        # Stage-2 latency fix 2c: 12 s by default, set after every warm-up call (those may compile).
        with tempfile.TemporaryDirectory() as tmp:
            tasks = Path(tmp) / 'warm.json'
            tasks.write_text(json.dumps(['close the drawer', 'put the cup next to the bowl', 'pick up the mug']))
            model, bot, flux, order, close = self.build(flux_warm_routed=True, warm_tasks=str(tasks))
        self.assertEqual(len(flux.calls), 2)
        self.assertEqual(flux.call_timeouts, [(router.FLUX_CALL_TIMEOUT_SEC, 2)])
        self.assertEqual(router.FLUX_CALL_TIMEOUT_SEC, 12.0)

    def test_flux_call_timeout_none_keeps_positronic_waits(self):
        model, bot, flux, order, close = self.build(flux_call_timeout=None)
        self.assertEqual(flux.call_timeouts, [(None, 0)])

    def test_flux_call_timeout_must_be_positive(self):
        for bad in (0, -1.0):
            with self.assertRaises(ValueError):
                self.build(flux_call_timeout=bad)

    def test_backend_is_stopped_when_molmobot_fails(self):
        with mock.patch.object(router, '_load_molmobot', side_effect=RuntimeError('oom')), \
                mock.patch.object(router, 'start_flux_backend', return_value=('proc',)), \
                mock.patch.object(router, 'close_flux_backend') as close:
            with self.assertRaises(RuntimeError):
                router.router_model.override(route_rule=RULE).instantiate()
        close.assert_called_once_with(('proc',))

    def test_droid_flux_command_model_has_the_flux_rule(self):
        self.assertEqual(router.COMMANDS['droid_flux'].kwargs['model'].kwargs['route_rule'], RULE)


if __name__ == '__main__':
    unittest.main()
