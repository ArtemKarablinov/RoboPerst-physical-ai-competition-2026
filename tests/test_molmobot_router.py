import json
import unittest
from pathlib import Path

import numpy as np
from positronic import keys
from positronic.offboard.spec import Model
from positronic.vendors import molmoact2

from roboperst import molmobot as mb
from roboperst.molmobot import router


class FakeModel(Model):
    def __init__(self, name):
        self.name = name
        self.calls = []
        self.ended = []
        self.closed = False
        self.call_timeouts = []  # (seconds, calls made before), from `router_model` on a FLUX fake

    def set_call_timeout(self, seconds):
        self.call_timeouts.append((seconds, len(self.calls)))

    def __call__(self, obs, *, session_id):
        self.calls.append((session_id, obs.get(mb.TASK)))
        return [{'model': self.name}]

    def end_session(self, session_id):
        self.ended.append(session_id)

    def meta(self):
        return {'type': self.name, 'checkpoint_id': f'{self.name}-ckpt'}

    def close(self):
        self.closed = True


def raw_obs(task):
    h, w = 48, 64
    return {
        keys.EXTERIOR_IMAGE: np.full((h, w, 3), 10, np.uint8),
        keys.EXTERIOR_IMAGE_2: np.full((h, w, 3), 20, np.uint8),
        keys.WRIST_IMAGE: np.full((h, w, 3), 30, np.uint8),
        keys.JOINTS: np.arange(7, dtype=np.float32) / 10,
        keys.GRIP: np.array([0.5], np.float32),
        keys.TASK: task,
    }


class RouteRuleTests(unittest.TestCase):
    def test_open_and_close_go_to_stock(self):
        for task in ('open the drawer', 'Open the fridge.', '  close the cabinet door', 'CLOSE the microwave'):
            self.assertEqual(router.route(task), router.MOLMOACT2, task)

    def test_everything_else_goes_to_molmobot(self):
        for task in ('pick up the mug', 'place the apple on the plate', 'opener on the table', 'reclose', '',
                     'pick up the bottle and close the lid'):
            self.assertEqual(router.route(task), router.MOLMOBOT, task)

    def test_leaderboard_split_is_30_30_260(self):
        tasks = [e['task'] for e in json.loads(Path('evals/lb-competition-v2-tasks.json').read_text())['episodes']]
        stock = [t for t in tasks if router.route(t) == router.MOLMOACT2]
        self.assertEqual(len(tasks), 320)
        self.assertEqual(len(stock), 60)
        self.assertTrue(all(t.strip().lower().startswith(('open', 'close')) for t in stock))

    def test_unknown_rule_is_refused(self):
        with self.assertRaises(ValueError):
            router.route('open the drawer', 'open_close_next')
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: FakeModel('a'), router.MOLMOACT2: FakeModel('b')}, route_rule='x')


class NextToRuleTests(unittest.TestCase):
    RULE = 'open_close_next_to'

    def test_next_to_goes_to_stock(self):
        for task in ('Pick up the mug and place it next to the bowl', 'put the apple NEXT TO the plate.',
                     'pick up the cup and place it next  to the kettle', 'open the drawer', 'Close the oven'):
            self.assertEqual(router.route(task, self.RULE), router.MOLMOACT2, task)

    def test_other_tasks_stay_on_molmobot(self):
        for task in ('pick up the mug', 'Pick up the apple and place it on the plate',
                     'Pick up the cup and place it in the bowl', 'place the mug nextto the bowl',
                     'move to the next shelf', 'pick up the mug next door', 'go to the next table',
                     'place it beside the bowl', 'opener on the table', 'reclose', '', 'contexts to the bowl'):
            self.assertEqual(router.route(task, self.RULE), router.MOLMOBOT, task)

    def test_default_rule_is_unchanged(self):
        self.assertEqual(router.route('Pick up the mug and place it next to the bowl'), router.MOLMOBOT)

    def test_leaderboard_split_is_76_244(self):
        episodes = json.loads(Path('evals/lb-competition-v2-tasks.json').read_text())['episodes']
        stock = [e for e in episodes if router.route(e['task'], self.RULE) == router.MOLMOACT2]
        self.assertEqual(len(episodes), 320)
        self.assertEqual(len(stock), 76)
        self.assertEqual(sorted({e['stratum'] for e in stock}), ['close', 'next_to', 'open'])
        self.assertEqual(sum(e['stratum'] == 'next_to' for e in stock), 16)
        # Every next_to episode is routed, and nothing outside open/close/next_to is.
        self.assertEqual(sum(e['stratum'] in ('open', 'close', 'next_to') for e in episodes), 76)

    def test_router_model_uses_the_rule(self):
        bot, act = FakeModel('molmobot'), FakeModel('molmoact2')
        model = router.RouterModel({router.MOLMOBOT: bot, router.MOLMOACT2: act}, route_rule=self.RULE)
        model({mb.TASK: 'Pick up the mug and place it next to the bowl'}, session_id='a')
        model({mb.TASK: 'Pick up the mug and place it on the bowl'}, session_id='b')
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.MOLMOACT2: 1})
        self.assertEqual(model.meta()['route_rule'], 'open|close|next to -> molmoact2, else molmobot')


class CloseNextToRuleTests(unittest.TestCase):
    RULE = 'close_next_to'

    def test_close_and_next_to_go_to_stock(self):
        for task in ('close the drawer', 'Close the oven', '  close the dark desk.',
                     'Pick up the mug and place it next to the bowl', 'open the box and put it next to the cup'):
            self.assertEqual(router.route(task, self.RULE), router.MOLMOACT2, task)

    def test_open_goes_to_molmobot(self):
        for task in ('open the drawer', 'Open the large wooden dresser.', 'pick up the mug', 'reclose',
                     'closet door', 'Pick up the cup and place it in the bowl', ''):
            self.assertEqual(router.route(task, self.RULE), router.MOLMOBOT, task)

    def test_router_model_reports_the_rule(self):
        bot, act = FakeModel('molmobot'), FakeModel('molmoact2')
        model = router.RouterModel({router.MOLMOBOT: bot, router.MOLMOACT2: act}, route_rule=self.RULE)
        model({mb.TASK: 'open the drawer'}, session_id='a')
        model({mb.TASK: 'close the drawer'}, session_id='b')
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.MOLMOACT2: 1})
        self.assertEqual(model.meta()['route_rule'], 'close|next to -> molmoact2, else molmobot')


class RouterModelTests(unittest.TestCase):
    def setUp(self):
        self.bot, self.act = FakeModel('molmobot'), FakeModel('molmoact2')
        self.model = router.RouterModel({router.MOLMOBOT: self.bot, router.MOLMOACT2: self.act})

    def test_route_is_fixed_on_the_first_call(self):
        self.assertEqual(self.model({mb.TASK: 'open the drawer'}, session_id='a'), [{'model': 'molmoact2'}])
        # A later observation with another text does not move the session.
        self.assertEqual(self.model({mb.TASK: 'pick up the mug'}, session_id='a'), [{'model': 'molmoact2'}])
        self.assertEqual(self.model({mb.TASK: 'pick up the mug'}, session_id='b'), [{'model': 'molmobot'}])
        self.assertEqual(self.model.calls, {router.MOLMOBOT: 1, router.MOLMOACT2: 2})

    def test_task_falls_back_to_the_molmoact2_key(self):
        self.model({molmoact2.TASK: 'close the oven'}, session_id='c')
        self.assertEqual(len(self.act.calls), 1)

    def test_end_session_goes_to_the_routed_model_only(self):
        self.model({mb.TASK: 'pick up the mug'}, session_id='a')
        self.model.end_session('a')
        self.model.end_session('never-called')
        self.assertEqual(self.bot.ended, ['a'])
        self.assertEqual(self.act.ended, [])
        # After the end, the same id is routed again from its first call.
        self.model({mb.TASK: 'open the drawer'}, session_id='a')
        self.assertEqual(len(self.act.calls), 1)

    def test_meta_and_close(self):
        meta = self.model.meta()
        self.assertEqual(meta['type'], 'router')
        self.assertIn('molmobot-ckpt', meta['checkpoint_id'])
        self.assertIn('molmoact2-ckpt', meta['checkpoint_id'])
        self.model.close()
        self.assertTrue(self.bot.closed and self.act.closed)

    def test_needs_both_models(self):
        with self.assertRaises(ValueError):
            router.RouterModel({router.MOLMOBOT: self.bot})


class RouterCodecTests(unittest.TestCase):
    def encode(self, pipeline, task='pick up the mug'):
        return pipeline.instantiate().codec.encode(raw_obs(task))

    def test_both_key_sets_are_written(self):
        obs = self.encode(router.droid)
        for k in (mb.EXO_IMAGE, mb.WRIST_IMAGE, mb.STATE, mb.TASK, molmoact2.IMAGES, molmoact2.STATE, molmoact2.TASK):
            self.assertIn(k, obs)
        self.assertEqual(obs[mb.TASK], 'pick up the mug')
        self.assertEqual(obs[molmoact2.TASK], 'pick up the mug')

    def test_molmobot_exterior_slot_follows_the_pipeline(self):
        self.assertEqual(int(self.encode(router.droid)[mb.EXO_IMAGE][0, 0, 0]), 10)
        self.assertEqual(int(self.encode(router.droid_exterior_2)[mb.EXO_IMAGE][0, 0, 0]), 20)

    def test_molmoact2_branch_matches_stock_droid_3cam(self):
        obs = self.encode(router.droid_exterior_2)
        self.assertEqual([int(im[0, 0, 0]) for im in obs[molmoact2.IMAGES]], [10, 20, 30])
        np.testing.assert_allclose(obs[molmoact2.STATE], list(np.arange(7) / 10) + [0.5], rtol=1e-6)
        # MolmoBot gets the grip in finger qpos units.
        np.testing.assert_allclose(obs[mb.STATE][-1], 0.5 * 0.824033, rtol=1e-6)

    def test_meta_matches_the_single_model_deployments(self):
        from positronic.vendors.molmoact2 import codecs as ma_codecs
        from roboperst.molmobot import server

        meta = router.droid.instantiate().meta()
        self.assertEqual(meta, server.pipeline.instantiate().meta())
        # The stock server's client-side contract (action decode, fps, stack) is the same.
        stock = server.pipeline.override(codec=ma_codecs.droid_3cam).instantiate().meta()
        self.assertEqual(meta, stock)


if __name__ == '__main__':
    unittest.main()


class ChunkModel(FakeModel):
    """Returns a chunk of `n` numbered actions."""

    def __init__(self, name, n=16):
        super().__init__(name)
        self.n = n

    def __call__(self, obs, *, session_id):
        super().__call__(obs, session_id=session_id)
        return [{'i': i} for i in range(self.n)]


class AlignedLeadTests(unittest.TestCase):
    """`schedule='aligned'` + `lead_skip_steps`: the fallback that a positronic 0.4.2 evaluator can build."""

    def model(self, skip, n=16):
        return router.RouterModel(
            {router.MOLMOBOT: ChunkModel('molmobot', n), router.MOLMOACT2: ChunkModel('molmoact2', n)},
            route_rule='open_close_next_to', lead_skip_steps=skip)

    @staticmethod
    def stack_spec(**kw):
        return router.droid.override(**kw).instantiate().local.to_spec()['seq'][0]

    def test_aligned_declares_chunked_schedule_v3_with_lead(self):
        self.assertEqual(self.stack_spec(schedule='aligned', lead_sec=0.4),
                         {'name': 'chunked_schedule', 'version': 3, 'args': {'fps': 15.0, 'inference_lead': 0.4}})

    def test_chunked_spec_is_unchanged(self):
        self.assertEqual(self.stack_spec(), {'name': 'chunked_schedule', 'version': 3, 'args': {'fps': 15.0}})

    def test_this_client_builds_aligned_but_not_rtc(self):
        from positronic.policy.spec import from_spec  # the venv's positronic is 0.4.2, like the board image

        for kw in ({}, {'schedule': 'aligned', 'lead_sec': 0.4}):
            from_spec(router.droid.override(**kw).instantiate().local.to_spec())
        with self.assertRaisesRegex(ValueError, "Unknown local-stack entry 'rtc_schedule'"):
            from_spec(router.droid.override(schedule='rtc').instantiate().local.to_spec())

    def test_bad_lead_and_schedule_are_refused(self):
        with self.assertRaises(ValueError):
            router.droid.override(schedule='aligned', lead_sec=0.0).instantiate()
        with self.assertRaises(ValueError):
            router.droid.override(schedule='nope').instantiate()
        with self.assertRaises(ValueError):
            self.model(-1)

    def test_skip_applies_after_the_first_call_of_each_session(self):
        m = self.model(6)
        first = m({mb.TASK: 'pick up the mug'}, session_id='a')
        self.assertEqual([a['i'] for a in first], list(range(16)))
        second = m({mb.TASK: 'pick up the mug'}, session_id='a')
        self.assertEqual([a['i'] for a in second], list(range(6, 16)))
        # A new session and the stock route start whole too.
        self.assertEqual(len(m({mb.TASK: 'open the drawer'}, session_id='b')), 16)
        self.assertEqual(len(m({mb.TASK: 'open the drawer'}, session_id='b')), 10)
        # After end_session the id starts over.
        m.end_session('a')
        self.assertEqual(len(m({mb.TASK: 'pick up the mug'}, session_id='a')), 16)

    def test_skip_keeps_the_last_action(self):
        m = self.model(6, n=4)
        m({mb.TASK: 'pick up the mug'}, session_id='a')
        self.assertEqual(m({mb.TASK: 'pick up the mug'}, session_id='a'), [{'i': 3}])

    def test_no_skip_by_default(self):
        m = self.model(0)
        for _ in range(3):
            self.assertEqual(len(m({mb.TASK: 'pick up the mug'}, session_id='a')), 16)
        self.assertNotIn('lead_skip_steps', m.meta())
        self.assertEqual(self.model(6).meta()['lead_skip_steps'], 6)

    def test_play_speed_refuses_lead_skip(self):
        with self.assertRaises(ValueError):  # raised before any weights load
            router.router_model.override(play_speed=1.5, lead_skip_steps=6).instantiate()
        with self.assertRaises(ValueError):
            router.router_model.override(play_speed_pick=2.0, lead_skip_steps=6).instantiate()
