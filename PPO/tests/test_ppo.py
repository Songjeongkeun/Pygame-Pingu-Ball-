import unittest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from stable_baselines3.common.env_checker import check_env

from PPO.env import JumpBlockEnv
from PPO.map_info import make_training_level, map_info, sections_for
from PPO.rewards import RewardTracker
from PPO.train import parse_args
from pingu_ball.levels import waypoint_direction
from tools.verify_tutorials import route


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.sections = sections_for(make_training_level())
        self.tracker = RewardTracker(self.sections)

    def land(self, block):
        return self.tracker.consume([('land', block)])[0]

    def test_special_block_alone_and_ordinary_bounces_pay_nothing(self):
        for block in ('start-0', 'start-1', 'spring-1-0', 'spring-1-0'):
            self.assertEqual(self.land(block), 0)
        self.assertEqual(self.tracker.completed, set())

    def test_next_floor_without_spring_pays_nothing(self):
        self.assertEqual(self.land('middle-0'), 0)
        self.assertEqual(self.land('middle-1'), 0)
        self.assertEqual(self.tracker.completed, set())

    def test_each_connected_deck_pays_only_once(self):
        self.land('spring-1-0')
        self.assertEqual(self.land('middle-0'), 10)
        for block in ('middle-1', 'middle-2', 'spring-1-0', 'middle-0'):
            self.assertEqual(self.land(block), 0)

    def test_wrong_intervening_landing_cancels_credit(self):
        self.land('spring-1-0')
        self.land('start-3')
        self.assertEqual(self.land('middle-0'), 0)

    def test_next_spring_can_complete_previous_and_arm_next(self):
        self.land('spring-1-0')
        self.assertEqual(self.land('spring-2-0'), 10)
        self.assertEqual(self.tracker.armed, 'jump-2')
        self.assertEqual(self.land('upper-0'), 10)

    def test_success_is_added_to_section_reward(self):
        self.land('spring-1-0')
        reward, _ = self.tracker.consume([('land', 'middle-0')], success=True)
        self.assertEqual(reward, 110)

    def test_failure_and_timeout_are_not_double_penalized(self):
        self.assertEqual(self.tracker.consume([], failure=True, timeout=True)[0], -25)
        self.assertEqual(self.tracker.consume([], failure=True)[0], 0)

    def test_timeout_without_failure_pays_minus_25(self):
        self.assertEqual(self.tracker.consume([], timeout=True)[0], -25)

    def test_reset_restores_first_completion(self):
        for _ in range(2):
            self.tracker.reset()
            self.land('spring-1-0')
            self.assertEqual(self.land('middle-0'), 10)


class EnvironmentTests(unittest.TestCase):
    def test_gymnasium_sb3_contract(self):
        env = JumpBlockEnv()
        check_env(env, warn=True)
        obs, _ = env.reset()
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(obs.dtype, np.float32)

    def test_source_map_matches_game_ui_and_export(self):
        info = map_info()
        env = JumpBlockEnv()
        self.assertEqual(info['world_size'], [env.world.physics.width, env.world.physics.height])
        self.assertEqual(info['ui_translation_x'], 250)
        self.assertEqual(info['sections'][0]['target_rect'], (826, 576, 256, 64))

    def test_real_route_yields_three_sections_and_success_total_130(self):
        witness = route(2)
        env = JumpBlockEnv(frame_skip=1)
        env.reset()
        total, paid = 0, []
        for direction, _ in witness.inputs:
            _, reward, terminated, truncated, info = env.step(direction + 1)
            total += reward
            paid.extend(info['awarded_sections'])
            if terminated or truncated:
                break
        self.assertTrue(info['is_success'])
        self.assertEqual(info['base_return'], 130)
        self.assertEqual(info['shaping_return'], 3)
        self.assertEqual(total, 133)
        self.assertEqual(paid, ['jump-1', 'jump-2', 'jump-3'])
        with self.assertRaises(RuntimeError):
            env.step(1)

    def test_frame_skip_preserves_landings_within_a_decision(self):
        env = JumpBlockEnv(frame_skip=4)
        env.reset()
        targets = [('spring-1', 730), ('spring-2', 1050), ('spring-3', 1306)]
        target_index, paid = 0, []
        for _ in range(1200):
            if target_index < 3:
                name, target = targets[target_index]
                if (env.world.last_landing or '').startswith(name):
                    target_index += 1
                target = targets[target_index][1] if target_index < 3 else 1562
            else:
                target = 1562
            action = waypoint_direction(env.world, target) + 1
            _, _, terminated, truncated, info = env.step(action)
            paid.extend(info['awarded_sections'])
            if terminated or truncated:
                break
        self.assertTrue(info['is_success'], info)
        self.assertEqual(env.base_return, 130)
        self.assertEqual(env.shaping_return, 3)
        self.assertEqual(env.episode_return, 133)
        self.assertEqual(paid, ['jump-1', 'jump-2', 'jump-3'])

    def test_timeout_reaches_exact_180_simulated_seconds(self):
        env = JumpBlockEnv(frame_skip=120)
        env.reset()
        total = 0
        for _ in range(180):
            _, reward, terminated, truncated, info = env.step(1)
            total += reward
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['reason'], 'time_limit')
        self.assertEqual(total, -25)
        self.assertAlmostEqual(env.world.time, 180, places=8)

    def test_failure_at_deadline_is_terminal_not_truncated(self):
        env = JumpBlockEnv()
        env.reset()
        def fail(*args):
            env.world.time = env.time_limit
            env.world.failed = True
            env.world.events = [('fail', 'collision')]
        with patch.object(env.world, 'step', side_effect=fail):
            _, reward, terminated, truncated, info = env.step(2)
        self.assertEqual(reward, -25)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['reason'], 'failure')

    def test_real_fall_is_minus_25(self):
        env = JumpBlockEnv()
        env.reset()
        env.world.ball.x = 100
        env.world.ball.y = env.world.physics.height + 13.9
        env.world.ball.vy = 500
        _, reward, terminated, truncated, info = env.step(1)
        self.assertEqual(reward, -25)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info['is_success'])

    def test_learning_rate_uses_approved_stable_default(self):
        from PPO.config import TrainConfig
        self.assertEqual(TrainConfig().learning_rate, 0.0001)
        self.assertEqual(parse_args([]).learning_rate, 0.0001)

    def test_invalid_batch_configuration_is_rejected(self):
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            parse_args(['--n-steps', '8', '--batch-size', '256'])


class BestModelTests(unittest.TestCase):
    def test_worse_policy_does_not_replace_successful_best_model(self):
        from PPO.callbacks import TrainingCallback
        from PPO.config import TrainConfig

        class TestPolicy:
            logger = MagicMock()
            good = True

            def predict(self, obs, deterministic):
                world = self.env.world
                if not self.good:
                    return 0, None
                if world.time == 0:
                    self.target_index = 0
                targets = [('spring-1', 730), ('spring-2', 1050), ('spring-3', 1306)]
                if (self.target_index < 3 and
                        (world.last_landing or '').startswith(targets[self.target_index][0])):
                    self.target_index += 1
                target = targets[self.target_index][1] if self.target_index < 3 else 1562
                return waypoint_direction(world, target) + 1, None

            def save(self, path):
                Path(str(path) + '.zip').write_text('successful-policy' if self.good else 'bad-policy')

        policy = TestPolicy()

        def make_env(**kwargs):
            policy.env = JumpBlockEnv(**kwargs)
            return policy.env

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'best').mkdir()
            callback = TrainingCallback(root, TrainConfig(eval_episodes=1))
            callback.model = policy
            try:
                with patch('PPO.callbacks.JumpBlockEnv', side_effect=make_env):
                    self.assertTrue(callback.evaluate())
                    best_bytes = (root / 'best/best_model.zip').read_bytes()
                    self.assertEqual(callback.best_reward, 130)
                    import json
                    metrics = json.loads((root/'best/metrics.json').read_text())
                    self.assertEqual(metrics['mean_reward'], 130)
                    self.assertEqual(metrics['mean_shaping_reward'], 3)
                    self.assertEqual(metrics['mean_total_reward'], 133)
                    policy.good = False
                    self.assertTrue(callback.evaluate())
                    self.assertEqual(callback.eval_success_rate, 0)
                    self.assertEqual(callback.best_reward, 130)
                    self.assertEqual((root / 'best/best_model.zip').read_bytes(), best_bytes)
            finally:
                callback.close()


class LearningDisplayTests(unittest.TestCase):
    def test_default_action_budget_is_200000(self):
        from PPO.config import TrainConfig
        self.assertEqual(TrainConfig().total_timesteps, 200_000)
        self.assertEqual(parse_args([]).timesteps, 200_000)
        self.assertEqual(parse_args([]).epochs, 5)

    def test_ppo_uses_and_updates_the_partial_final_rollout(self):
        import torch
        from PPO.algorithm import BudgetedPPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        torch.set_num_threads(1)
        vec = DummyVecEnv([JumpBlockEnv, JumpBlockEnv])
        try:
            model = BudgetedPPO('MlpPolicy', vec, n_steps=16, batch_size=8,
                                n_epochs=1, learning_rate=1.0, device='cpu', seed=42)
            # Fail if training ever tries to consult an existing route helper.
            with patch('pingu_ball.levels.waypoint_direction', side_effect=AssertionError('oracle')):
                with patch('tools.verify_tutorials.route', side_effect=AssertionError('oracle')):
                    model.learn(total_timesteps=72)
            self.assertEqual(model.num_timesteps, 72)
            self.assertEqual(model.rollout_buffer.buffer_size, 4)
            self.assertEqual(model._n_updates, 3)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'model'
                model.save(path)
                loaded = BudgetedPPO.load(path, env=vec, device='cpu')
                loaded.learn(total_timesteps=12, reset_num_timesteps=False)
                self.assertEqual(loaded.num_timesteps, 84)
        finally:
            vec.close()

    def test_displayed_probabilities_match_policy_and_do_not_sample(self):
        import torch
        from stable_baselines3 import PPO
        from PPO.policy_stats import action_probabilities
        env = JumpBlockEnv()
        model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, device='cpu', seed=42)
        obs, _ = env.reset()
        rng = torch.random.get_rng_state().clone()
        probabilities = action_probabilities(model, obs)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        tensor, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            expected = model.policy.get_distribution(tensor).distribution.probs[0].numpy()
        np.testing.assert_allclose(probabilities, expected)
        self.assertEqual(probabilities.shape, (3,))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)
        env.close()

    def test_trends_keep_entire_run_and_use_last_100_completed_episodes(self):
        from PPO.visualization import TrainingViewer
        viewer = object.__new__(TrainingViewer)
        viewer.history = []
        viewer.record_episode(1, 130, True)
        for number in range(2, 102):
            viewer.record_episode(number, -25, False)
        self.assertEqual(len(viewer.history), 101)
        self.assertEqual(viewer.history[0]['success_rate'], 1)
        self.assertEqual(viewer.history[-1]['success_rate'], 0)
        self.assertEqual(viewer.history[-1]['mean_reward'], -25)
        self.assertAlmostEqual(viewer.history[-2]['success_rate'], 0.01)

    def test_unrepresentable_exact_action_budget_is_rejected(self):
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            parse_args(['--timesteps', '301', '--n-envs', '4'])

    def test_invalid_learning_rate_is_rejected(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                parse_args(['--learning-rate', value])

    def test_discount_defaults_to_one_and_accepts_explicit_one(self):
        from PPO.config import TrainConfig
        self.assertEqual(TrainConfig().gamma, 1.0)
        self.assertEqual(parse_args([]).gamma, 1.0)
        self.assertEqual(parse_args(['--gamma', '1.0']).gamma, 1.0)

    def test_invalid_discount_is_rejected(self):
        for value in ('-0.1', '1.1', 'nan', 'inf'):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                parse_args(['--gamma', value])

    def test_health_detects_a_saturated_policy_without_changing_random_state(self):
        import torch
        from stable_baselines3 import PPO
        from PPO.policy_stats import policy_diagnostics
        env = JumpBlockEnv()
        model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, device='cpu', seed=42)
        obs, _ = env.reset()
        initial = policy_diagnostics(model, np.stack([obs, obs]))
        self.assertGreater(initial['normalized_entropy'], 0.9)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.copy_(torch.tensor([100.0, 0.0, 0.0]))
        rng = torch.random.get_rng_state().clone()
        health = policy_diagnostics(model, np.stack([obs, obs]))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertLess(health['normalized_entropy'], 0.01)
        self.assertGreater(health['left_probability'], 0.999)
        env.close()

    def test_approved_learning_rate_does_not_repeat_initial_policy_collapse(self):
        import torch
        from PPO.algorithm import BudgetedPPO
        from PPO.config import TrainConfig
        from PPO.policy_stats import action_probabilities
        from stable_baselines3.common.vec_env import DummyVecEnv
        torch.set_num_threads(1)
        config = TrainConfig()
        vec = DummyVecEnv([JumpBlockEnv for _ in range(4)])
        try:
            model = BudgetedPPO('MlpPolicy', vec, learning_rate=config.learning_rate,
                n_steps=config.n_steps, batch_size=config.batch_size, n_epochs=config.n_epochs,
                gamma=config.gamma, ent_coef=config.ent_coef,
                target_kl=config.target_kl, seed=42, device='cpu',
                policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128])})
            model.learn(4096)
            obs, _ = vec.envs[0].reset()
            probabilities = action_probabilities(model, obs)
            self.assertTrue(np.isfinite(probabilities).all())
            self.assertLess(float(probabilities.max()), 0.99)
            self.assertTrue((probabilities > 0.01).all(), probabilities)
        finally:
            vec.close()

    def test_deadline_penalty_is_not_augmented_with_post_deadline_value(self):
        import torch
        from PPO.algorithm import BudgetedPPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        vec = DummyVecEnv([lambda: JumpBlockEnv(frame_skip=24, time_limit=.2)])
        try:
            model = BudgetedPPO('MlpPolicy', vec, n_steps=2, batch_size=2,
                                n_epochs=1, gamma=1.0, device='cpu', seed=42)
            with patch.object(model.policy, 'predict_values',
                              side_effect=lambda obs: torch.full((obs.shape[0], 1), 123.0)):
                model.learn(2)
            np.testing.assert_allclose(model.rollout_buffer.rewards, -25)
            np.testing.assert_allclose(model.rollout_buffer.returns, -25)
        finally:
            vec.close()


if __name__ == '__main__':
    unittest.main()
