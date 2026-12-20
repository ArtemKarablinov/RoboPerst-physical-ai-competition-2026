"""Tests of --model.play_speed_open (stage-src-open10): open sessions at their own play speed."""

import math
import unittest

import numpy as np

from roboperst import molmobot as mb
from roboperst.molmobot import model as model_mod
from roboperst.molmobot import router
from roboperst.molmobot.model import MolmoBotModel
from test_molmobot_inpaint import A, H, FakeAgent, encoded


def ramp_agent():
    want = np.zeros((H, A))
    want[:, :7] = np.linspace(0.01, 0.16, H)[:, None]
    return FakeAgent(want)


class OpenSpeedTests(unittest.TestCase):
    def test_open_prompt_rule(self):
        for task in ('open the drawer.', 'Open the tall dark refrigerator.', '  open the cabinet', 'OPEN the box'):
            self.assertTrue(model_mod.is_open_prompt(task), task)
        for task in ('opener on the table', 'close the drawer.', 'pick up the egg.', 'reopen the box', '',
                     'pick up the can opener.', 'place the cup in the open drawer.'):
            self.assertFalse(model_mod.is_open_prompt(task), task)

    def test_open_session_at_its_own_speed(self):
        m = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.75, play_speed_open=1.0,
                          agent=ramp_agent())
        op = dict(encoded(), **{mb.TASK: 'open the drawer.'})
        place = dict(encoded(), **{mb.TASK: 'pick up the egg and place it on the bowl.'})
        pick = dict(encoded(), **{mb.TASK: 'pick up the egg.'})
        self.assertEqual(len(m(op, session_id='o')), H)
        self.assertEqual(len(m(place, session_id='p')), math.ceil(H / 1.75))
        self.assertEqual(len(m(pick, session_id='k')), math.ceil(H / 1.75))
        self.assertEqual(len(m(place, session_id='o')), H)  # fixed on the first call
        meta = m.meta()
        self.assertEqual((meta['play_speed'], meta['play_speed_open']), (1.75, 1.0))
        self.assertNotIn('play_speed_pick', meta)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            m.end_session('p')
            m.end_session('o')
        self.assertIn('play_speed 1.75: session p', logs.output[0])
        self.assertFalse(any('session o' in line for line in logs.output))  # 1x sessions are not logged

    def test_open_and_pick_speeds_together(self):
        m = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.5, play_speed_pick=2.0,
                          play_speed_open=1.25, agent=ramp_agent())
        self.assertEqual(m.session_speed('pick up the egg.'), 2.0)
        self.assertEqual(m.session_speed('open the drawer.'), 1.25)
        self.assertEqual(m.session_speed('close the drawer.'), 1.5)
        self.assertEqual(m.session_speed('pick up the egg and place it on the bowl.'), 1.5)
        self.assertEqual(len(m(dict(encoded(), **{mb.TASK: 'open the drawer.'}), session_id='o')), math.ceil(H / 1.25))

    def test_off_by_default(self):
        m = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.75, agent=ramp_agent())
        self.assertNotIn('play_speed_open', m.meta())
        self.assertEqual(m.session_speed('open the drawer.'), 1.75)
        self.assertEqual(len(m(dict(encoded(), **{mb.TASK: 'open the drawer.'}), session_id='o')), math.ceil(H / 1.75))
        plain = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, agent=ramp_agent())
        self.assertNotIn('play_speed', plain.meta())
        self.assertNotIn('play_speed_open', plain.meta())
        # play_speed 1 with play_speed_open set: the meta still names both
        m1 = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed_open=1.0, agent=ramp_agent())
        self.assertEqual((m1.meta()['play_speed'], m1.meta()['play_speed_open']), (1.0, 1.0))

    def test_checks(self):
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', play_speed_open=0.5, agent=ramp_agent())
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', play_speed_open=1.5, agent=ramp_agent())
        MolmoBotModel('ckpt', inpaint='rtc', play_speed_open=1.0, agent=ramp_agent())  # 1x is allowed with inpaint

    def test_router_refuses_lead_skip(self):
        with self.assertRaises(ValueError):  # raised before any weights load
            router.router_model.override(play_speed_open=1.5, lead_skip_steps=6).instantiate()

    def test_close_next_to_sends_open_to_molmobot(self):
        self.assertEqual(router.route('open the drawer.', 'close_next_to'), router.MOLMOBOT)
        self.assertEqual(router.route('open the drawer.', 'open_close_next_to'), router.MOLMOACT2)
        self.assertEqual(router.route('close the drawer.', 'close_next_to'), router.MOLMOACT2)


if __name__ == '__main__':
    unittest.main()
