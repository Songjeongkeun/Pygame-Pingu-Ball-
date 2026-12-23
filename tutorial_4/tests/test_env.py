"""4번 공통 규격 환경 검사.

실행: python -m unittest discover -s tutorial_4/tests -t .
"""
import unittest

import numpy as np

from rl.milestone_env import OBS_SIZE, MilestoneEnv
from tutorial_4.env import StartMix, Stage4Bonus, Stage4CommonEnv


def scripted_actions(n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 3, size=n)


class Stage4EnvTest(unittest.TestCase):
    def test_spec_matches_team(self):
        env = Stage4CommonEnv(repeat=12)
        team = MilestoneEnv(stage=4, limit=180., repeat=12)
        self.assertEqual(env.action_space.n, 3)
        self.assertEqual(env.observation_space.shape, (OBS_SIZE,))
        self.assertEqual(env.observation_space, team.observation_space)

    def test_physics_and_observation_identical_to_team(self):
        """같은 행동열에서 관측·종료·팀 보상 기록이 팀 환경과 완전히 같아야 한다."""
        for seed in range(3):
            env = Stage4CommonEnv(repeat=12)
            team = MilestoneEnv(stage=4, limit=180., repeat=12)
            a, _ = env.reset()
            b, _ = team.reset()
            np.testing.assert_array_equal(a, b)
            for action in scripted_actions(400, seed):
                a, _, da, _, ia = env.step(int(action))
                b, rb, db, _, ib = team.step(int(action))
                np.testing.assert_array_equal(a, b)
                self.assertEqual(da, db)
                self.assertEqual(ia['episode_return'], ib['episode_return'])
                if da:
                    break

    def test_reward_accounting(self):
        """학습 보상 합계 = 팀 원점수 + 4번 전용 보상 (+ 포텐셜 0)."""
        for seed in range(6):
            env = Stage4CommonEnv(repeat=12)
            env.reset()
            total = 0.
            for action in scripted_actions(2000, seed + 10):
                _, r, done, _, info = env.step(int(action))
                total += r * 100.
                if done:
                    break
            expected = info['episode_return'] + 10. * info['lift_first'] + 10. * info['lift_high']
            self.assertAlmostEqual(total, expected, places=6)
            self.assertAlmostEqual(info['personal_return'],
                                   10. * info['lift_first'] + 10. * info['lift_high'])
            kinds = [e['kind'] for e in info['personal_events']]
            self.assertEqual(len(kinds), len(set(kinds)))  # 한 판에 한 번씩만

    def test_potential_shaping_telescopes(self):
        """포텐셜 보상을 켜도 한 판의 포텐셜 합계는 0이다(종료 포텐셜 0, 시작 포텐셜 0)."""
        env = Stage4CommonEnv(repeat=12, bonus=Stage4Bonus(approach=.05))
        env.reset()
        for action in [2] * 300:
            _, _, done, _, info = env.step(action)
            if done:
                break
        self.assertTrue(done)
        self.assertAlmostEqual(info['approach_return'], 0., places=9)

    def test_lift_landing_scored_from_real_event(self):
        """공을 리프트 바로 위로 옮겨 실제 착지 이벤트로 lift_first가 생기는지 확인한다."""
        env = Stage4CommonEnv(repeat=12)
        env.reset()
        world = env.raw.world
        lx, ly, lw, _ = world.special.platforms['lift'].rect_at(world.time, world.physics)
        world.ball.x, world.ball.y = lx + lw / 2, ly - 40.
        world.ball.vx = world.ball.vy = 0.
        got = False
        for _ in range(20):
            _, r, done, _, info = env.step(1)
            if info['lift_first']:
                got = True
                break
            if done:
                break
        self.assertTrue(got)
        self.assertGreaterEqual(info['personal_return'], 10.)


class CurriculumStartTest(unittest.TestCase):
    def test_default_is_original_start(self):
        env = Stage4CommonEnv(repeat=12)
        team = MilestoneEnv(stage=4, limit=180., repeat=12)
        a, info = env.reset()
        b, _ = team.reset()
        self.assertEqual(info['start'], 'original')
        np.testing.assert_array_equal(a, b)

    def test_lift_start_lands_on_lift_without_free_bonus(self):
        env = Stage4CommonEnv(repeat=12, starts=StartMix(original=0., lift=1.))
        obs, info = env.reset()
        self.assertEqual(info['start'], 'lift')
        self.assertTrue(info['lift_first'])
        landed = False
        for _ in range(30):
            obs, r, done, _, info = env.step(1)
            self.assertFalse(done)
            if info['lift_contacts']:
                landed = True
                break
        self.assertTrue(landed)
        self.assertNotIn('lift_first', [e['kind'] for e in info['personal_events']])

    def test_edge_start_is_on_start_platform(self):
        env = Stage4CommonEnv(repeat=12, starts=StartMix(original=0., edge=1.))
        _, info = env.reset()
        self.assertEqual(info['start'], 'edge')
        for _ in range(12):  # 무입력이면 시작 발판 위에서 계속 반동한다
            _, _, done, _, info = env.step(1)
            self.assertFalse(done)

    def test_mix_uses_all_starts(self):
        env = Stage4CommonEnv(repeat=12, starts=StartMix(.35, .2, .25, .2), seed=0)
        seen = {env.reset()[1]['start'] for _ in range(80)}
        self.assertEqual(seen, {'original', 'edge', 'lift', 'finish'})


class GapBonusTest(unittest.TestCase):
    def run_lift(self, actions, gap=10.):
        env = Stage4CommonEnv(repeat=12, bonus=Stage4Bonus(gap=gap), starts=StartMix(original=0., lift=1.))
        env.reset()
        for a in actions + [1] * 60:
            _, _, done, _, info = env.step(a)
            if done:
                break
        return info

    def test_high_jump_pays_gap_once(self):
        info = self.run_lift([1] * 30 + [2] * 6)  # 리프트가 높을 때 오른쪽으로 건넌다
        self.assertEqual(info['milestones'], ['lift-to-finish'])
        self.assertAlmostEqual(info['gap_return'], 10.)
        self.assertAlmostEqual(info['shaped_return'], info['episode_return'] + info['personal_return'])

    def test_low_jump_gets_nothing(self):
        info = self.run_lift([2] * 6)  # 리프트가 낮을 때 뛰어들면 틈에 빠진다
        self.assertEqual(info['gap_return'], 0.)
        self.assertFalse(info['success'])

    def test_gap_off_by_default(self):
        info = self.run_lift([1] * 30 + [2] * 6, gap=0.)
        self.assertEqual(info['gap_return'], 0.)


class GoalApproachTest(unittest.TestCase):
    def test_goal_potential_only_after_milestone_and_telescopes(self):
        env = Stage4CommonEnv(repeat=12, bonus=Stage4Bonus(goal_approach=.02),
                              starts=StartMix(original=0., lift=1.))
        env.reset()
        shaping = []
        for a in [1] * 30 + [2] * 6 + [2] * 200:
            _, _, done, _, info = env.step(a)
            if not info['milestones']:
                self.assertEqual(env.phi, 0.)
            if done:
                break
        self.assertTrue(info['success'])
        self.assertAlmostEqual(info['approach_return'], 0., places=9)  # 종료 시 포텐셜 0


class FinishTimeCostTest(unittest.TestCase):
    def test_cost_only_after_reaching_finish(self):
        env = Stage4CommonEnv(repeat=12, bonus=Stage4Bonus(finish_time_cost=.2),
                              starts=StartMix(original=0., lift=1.))
        env.reset()
        steps_on_finish = 0
        for a in [1] * 30 + [2] * 206:
            was = bool(env.raw.tracker.completed)
            _, _, done, _, info = env.step(a)
            steps_on_finish += was
            if done:
                break
        self.assertTrue(info['success'])
        self.assertGreater(steps_on_finish, 0)
        self.assertAlmostEqual(info['finish_time_return'], -.2 * steps_on_finish)
        self.assertAlmostEqual(info['shaped_return'], info['episode_return'] + info['personal_return']
                               + info['approach_return'])


class TrainingCutoffTest(unittest.TestCase):
    def test_cutoff_ends_waiting_with_penalty_and_keeps_observation(self):
        env = Stage4CommonEnv(repeat=12, cutoff=6.)
        team = MilestoneEnv(stage=4, limit=180., repeat=12)
        env.reset()
        team.reset()
        for t in range(200):
            obs, _, done, _, info = env.step(1)
            team_obs, _, _, _, _ = team.step(1)
            if not done:
                np.testing.assert_array_equal(obs, team_obs)  # 관측은 팀 환경(180초)과 같다
            else:
                break
        self.assertTrue(info['training_cutoff'])
        self.assertEqual(info['reason'], 'training_cutoff')
        self.assertAlmostEqual(info['seconds'], 6., places=6)
        self.assertAlmostEqual(info['personal_return'], -25.)
        self.assertEqual(info['episode_return'], 0.)  # 팀 기록은 바꾸지 않는다

    def test_no_cutoff_by_default(self):
        env = Stage4CommonEnv(repeat=12)
        env.reset()
        for _ in range(80):
            _, _, done, _, info = env.step(1)
        self.assertFalse(done)
        self.assertFalse(info['training_cutoff'])


class FinishStartTest(unittest.TestCase):
    def test_finish_start_reaches_goal_without_milestone_bonus(self):
        env = Stage4CommonEnv(repeat=12, bonus=Stage4Bonus(goal_approach=.02),
                              starts=StartMix(original=0., finish=1.))
        _, info = env.reset()
        self.assertEqual(info['start'], 'finish')
        for _ in range(200):
            _, _, done, _, info = env.step(2)
            if done:
                break
        self.assertTrue(info['success'])
        self.assertEqual(info['episode_return'], 100.)  # 구간 +10은 다시 주지 않는다
        self.assertEqual(info['personal_return'], 0.)
        # 포텐셜 합계는 -Φ(시작) = -0.02 * 32px (시작 상태마다 정해진 상수라 최적 정책은 그대로다)
        self.assertAlmostEqual(info['approach_return'], -.02 * 32., places=6)

    def test_finish_start_waits_safely(self):
        env = Stage4CommonEnv(repeat=12, starts=StartMix(original=0., finish=1.))
        env.reset()
        for _ in range(30):
            _, _, done, _, _ = env.step(1)
            self.assertFalse(done)


if __name__ == '__main__':
    unittest.main()
