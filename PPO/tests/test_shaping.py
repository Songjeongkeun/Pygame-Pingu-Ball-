"""Flight hints must be real, bounded and separate from common rewards."""
import unittest
from types import SimpleNamespace

from PPO.config import ShapingConfig
from PPO.env import JumpBlockEnv
from PPO.map_info import Section
from PPO.rewards import RewardTracker
from pingu_ball.engine import Platform


class ShapingTests(unittest.TestCase):
    def setUp(self):
        self.source = Platform('source', 0, 320, kind='spring')
        self.target = Platform('target', 128, 192)
        section = Section('jump', 'source', ('target',),
                          self.source.rect_at(0), self.target.rect_at(0))
        self.tracker = RewardTracker((section,), shaping_config=ShapingConfig())
        self.world = SimpleNamespace(
            physics=SimpleNamespace(radius=14.), ball=SimpleNamespace(x=0., y=170.),
            platforms=[self.source, self.target], time=1., switches={}, failed=False, events=[])

    def arm(self):
        self.assertEqual(self.tracker.consume([('land', 'source')])[0], 0.)

    def shape(self, old=(0., 158.), **kwargs):
        return self.tracker.shape(self.world, old, .99, **kwargs)

    def test_normal_bounce_or_target_contact_without_spring_pays_zero(self):
        self.world.ball.x = 140.
        self.assertEqual(self.shape()[0], 0.)
        self.assertEqual(self.tracker.consume([('land', 'target')])[0], 0.)

    def test_height_then_alignment_then_real_landing_have_separate_rewards(self):
        self.arm()
        amount, events = self.shape()
        self.assertEqual(amount, .5)
        self.assertEqual([event['kind'] for event in events], ['height'])
        self.assertEqual(self.tracker.progress_by_source()['source'], .25)
        self.world.ball.x = 140.
        amount, events = self.shape((100., 170.))
        self.assertEqual(amount, .5)
        self.assertEqual([event['kind'] for event in events], ['alignment'])
        self.assertEqual(self.tracker.progress_by_source()['source'], .5)
        self.assertEqual(self.tracker.consume([('land', 'target')])[0], 10.)
        self.assertEqual(self.tracker.progress_by_source()['source'], 1.)
        self.assertEqual(self.shape()[0], 0.)

    def test_repeated_frames_and_spring_revisits_cannot_farm_bonuses(self):
        self.arm()
        self.world.ball.x = 140.
        self.assertEqual(self.shape()[0], 1.)
        for _ in range(100):
            self.assertEqual(self.shape()[0], 0.)
        self.tracker.consume([('land', 'wrong')])
        self.arm()
        self.assertEqual(self.shape()[0], 0.)
        self.tracker.reset()
        self.arm()
        self.assertEqual(self.shape()[0], 1.)

    def test_wrong_landing_cancels_the_flight_before_any_milestone(self):
        self.arm()
        self.world.events = [('land', 'wrong')]
        self.assertEqual(self.shape()[0], 0.)
        self.tracker.consume(self.world.events)
        self.world.events = []
        self.assertEqual(self.shape()[0], 0.)

    def test_failure_and_timeout_do_not_issue_new_bonuses(self):
        self.arm()
        self.world.failed = True
        self.assertEqual(self.shape()[0], 0.)
        self.world.failed = False
        self.assertEqual(self.shape(timeout=True)[0], 0.)
        self.assertFalse(self.tracker.height_completed)
        self.assertEqual(self.tracker.consume([], failure=True, timeout=True)[0], -25.)
        self.assertEqual(self.shape()[0], 0.)

    def test_swept_band_entry_and_simultaneous_alignment(self):
        self.arm()
        self.world.ball.y = 198.  # Feet pass completely through the +-16 band.
        self.assertEqual(self.shape((0., 158.))[0], .5)
        # Crossing the height and horizontal ranges at different instants must
        # not count as simultaneous entry.
        self.assertFalse(self.tracker._segment_enters((0., -10.), (10., 10.), (8., 10.), 1.))

    def test_height_below_the_source_is_supported_without_upward_condition(self):
        self.target.y = 448.
        self.arm()
        self.world.ball.y = 426.  # Feet at 440, eight pixels above target.
        self.assertEqual(self.shape((0., 400.))[0], .5)
        self.world.ball.x = 140.
        self.assertEqual(self.shape((100., 426.))[0], .5)

    def test_hints_can_be_disabled_for_a_baseline_comparison(self):
        self.tracker.shaping_config = ShapingConfig(enabled=False)
        self.arm()
        self.world.ball.x = 140.
        self.assertEqual(self.shape()[0], 0.)
        self.assertEqual(self.tracker.consume([('land', 'target')])[0], 10.)

    def test_only_original_tutorial_enables_hints_automatically(self):
        for stage in (1, 2):
            env = JumpBlockEnv(regular_stage=stage)
            try:
                self.assertFalse(env.shaping_config.enabled)
            finally:
                env.close()

    def test_real_default_frame_skip_preserves_milestones_and_event_sums(self):
        from PPO.observations import OBSERVATION_SIZE
        for skip in (1, 20):
            with self.subTest(frame_skip=skip):
                env = JumpBlockEnv(frame_skip=skip)
                obs, _ = env.reset()
                try:
                    # Controlled physics fixture only; training always uses
                    # the original spawn and never consults this setup.
                    source = next(p for p in env.world.platforms if p.id == 'spring-1-0')
                    env.world.ball.x = source.x+source.w/2
                    env.world.ball.y = source.y-env.world.physics.radius-.001
                    env.world.ball.vy = 20.
                    milestones = []
                    for _ in range(240):
                        obs, reward, done, truncated, info = env.step(2)
                        self.assertEqual(sum(e['amount'] for e in info['reward_events']), reward)
                        self.assertEqual(info['step_base_reward']+info['step_shaping_reward'], reward)
                        milestones.extend(e['kind'] for e in info['reward_events'])
                        if info['sections_completed'] or done or truncated:
                            break
                    self.assertEqual(info['sections_completed'], 1)
                    self.assertEqual(info['base_return'], 10.)
                    self.assertEqual(info['shaping_return'], 1.)
                    self.assertEqual(info['episode_return'], 11.)
                    self.assertEqual(milestones, ['height', 'alignment', 'section'])
                    self.assertEqual(obs.shape, (OBSERVATION_SIZE,))
                    self.assertTrue(env.observation_space.contains(obs))
                    _, reset_info = env.reset()
                    self.assertEqual(reset_info['base_return'], 0.)
                    self.assertEqual(reset_info['shaping_return'], 0.)
                    self.assertFalse(reset_info['reward_events'])
                    self.assertFalse(reset_info['height_milestones'])
                finally:
                    env.close()


class ShapingHistoryTests(unittest.TestCase):
    def test_curves_preserve_common_auxiliary_and_total_rewards(self):
        from PPO.visualization import TrainingViewer
        viewer = object.__new__(TrainingViewer)
        viewer.history = []
        viewer.record_episode(1, -24.5, False, base_reward=-25., shaping_reward=.5)
        viewer.record_episode(2, 133., True, base_reward=130., shaping_reward=3.)
        row = viewer.history[-1]
        self.assertEqual(row['mean_base_reward'], 52.5)
        self.assertEqual(row['mean_shaping_reward'], 1.75)
        self.assertEqual(row['mean_reward'], 54.25)
        self.assertEqual(row['success_rate'], .5)


if __name__ == '__main__':
    unittest.main()
