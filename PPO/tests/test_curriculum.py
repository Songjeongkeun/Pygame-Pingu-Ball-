import unittest
from dataclasses import replace
import numpy as np

from PPO.curriculum import Curriculum, practice_level, sample_task
from PPO.env import JumpBlockEnv
from PPO.features import LocalGeometryExtractor
from PPO.map_info import connected_components
from PPO.observations import (OBSERVATION_SCHEMA, OBSERVATION_SIZE, STATE_FEATURES,
                              PLATFORM_SLOTS, PLATFORM_FEATURES)
from pingu_ball.engine import Level, Platform


class GeneralObservationTests(unittest.TestCase):
    def test_all_regular_maps_and_practice_tasks_share_one_space(self):
        from stable_baselines3.common.env_checker import check_env
        spaces = []
        for stage in range(1, 13):
            env = JumpBlockEnv(regular_stage=stage)
            obs, _ = env.reset(seed=42)
            spaces.append(env.observation_space)
            self.assertEqual(obs.shape, (OBSERVATION_SIZE,))
            self.assertTrue(env.observation_space.contains(obs), stage)
            env.close()
        for difficulty in range(4):
            env = JumpBlockEnv(level=practice_level(difficulty, 12, 'test')[0])
            check_env(env, warn=True)
            self.assertEqual(env.observation_space, spaces[0])

    def test_shared_encoder_is_invariant_to_tile_slot_permutations(self):
        import torch
        torch.set_num_threads(1)
        env = JumpBlockEnv()
        obs, _ = env.reset()
        permuted = obs.copy()
        stop = STATE_FEATURES+PLATFORM_SLOTS*PLATFORM_FEATURES
        tiles = permuted[STATE_FEATURES:stop].reshape(PLATFORM_SLOTS, PLATFORM_FEATURES)
        tiles[:] = tiles[::-1].copy()
        encoder = LocalGeometryExtractor(env.observation_space)
        with torch.no_grad():
            first = encoder(torch.from_numpy(obs[None]))
            second = encoder(torch.from_numpy(permuted[None]))
            empty = encoder(torch.zeros((1, OBSERVATION_SIZE)))
        torch.testing.assert_close(first, second)
        self.assertTrue(torch.isfinite(empty).all())

    def test_old_fixed_map_models_are_rejected_with_a_clear_message(self):
        from PPO.artifacts import require_current_schema
        with self.assertRaisesRegex(ValueError, '새로 학습'):
            require_current_schema({'tutorial': 2})
        require_current_schema({'observation_schema': OBSERVATION_SCHEMA})

    def test_new_encoder_checkpoint_and_curriculum_can_resume_together(self):
        import json
        import tempfile
        from pathlib import Path
        import torch
        from stable_baselines3.common.vec_env import DummyVecEnv
        from PPO.algorithm import BudgetedPPO
        from PPO.artifacts import save_model
        from PPO.policy_stats import action_probabilities
        torch.set_num_threads(1)
        curriculum = Curriculum()
        vec = DummyVecEnv([lambda: JumpBlockEnv(curriculum=curriculum)])
        model = BudgetedPPO('MlpPolicy', vec, n_steps=8, batch_size=8, n_epochs=1,
            learning_rate=.0003, gamma=1., seed=42, device='cpu',
            policy_kwargs={'features_extractor_class': LocalGeometryExtractor,
                           'share_features_extractor': False})
        try:
            model.learn(32)
            obs = vec.reset()[0]
            expected = action_probabilities(model, obs)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'model'
                save_model(model, path, curriculum)
                restored = Curriculum.restore(json.loads(path.with_suffix('.curriculum.json').read_text()))
                self.assertEqual(restored, curriculum)
                loaded = BudgetedPPO.load(path, env=vec, device='cpu')
                np.testing.assert_allclose(action_probabilities(loaded, obs), expected)
                loaded.learn(16, reset_num_timesteps=False)
                self.assertEqual(loaded.num_timesteps, 48)
        finally:
            vec.close()


class CurriculumTests(unittest.TestCase):
    def fingerprint(self, level):
        return (level.spawn, level.goal, tuple((p.x, p.y, p.kind) for p in level.platforms))

    def test_layouts_are_reproducible_and_data_splits_are_disjoint(self):
        first, identity = practice_level(1, 15, 'train')
        repeat, repeated_identity = practice_level(1, 15, 'train')
        self.assertEqual(self.fingerprint(first), self.fingerprint(repeat))
        self.assertEqual(identity, repeated_identity)
        signatures = {self.fingerprint(practice_level(1, 15, split)[0])
                      for split in ('train', 'validation', 'test')}
        self.assertEqual(len(signatures), 3)
        for split, remainder in (('train', 0), ('validation', 1), ('test', 2)):
            _, identity = practice_level(1, 15, split)
            self.assertEqual(int(identity.split(':')[-1]) % 3, remainder)

    def test_both_directions_and_up_down_level_transfers_are_generated(self):
        directions, height_changes = set(), set()
        for seed in range(80):
            level, _ = practice_level(1, seed)
            directions.add(int(np.sign(level.goal[0]+32-level.spawn[0])))
            source = next(p for p in level.platforms if p.id == 'deck-0-2')
            target = next(p for p in level.platforms if p.id == 'deck-1-0')
            height_changes.add(int(np.sign(target.y-source.y)))
            self.assertFalse(level.no_fish_waypoints)
            self.assertFalse(level.fish_waypoints)
        self.assertEqual(directions, {-1, 1})
        self.assertEqual(height_changes, {-1, 0, 1})

    def test_promotion_requires_two_independent_sufficient_validation_batches(self):
        curriculum = Curriculum()
        self.assertFalse(curriculum.validate(1., 1, 100))
        self.assertFalse(curriculum.validate(.9, 6, 200))
        self.assertFalse(curriculum.validate(.4, 6, 300))
        self.assertFalse(curriculum.validate(.9, 6, 400))
        self.assertTrue(curriculum.validate(.9, 6, 500))
        self.assertEqual(curriculum.stage, 1)
        self.assertEqual(Curriculum.restore(curriculum.snapshot()), curriculum)

    def test_training_resets_do_not_promote_and_full_stage_rehearses(self):
        curriculum = Curriculum()
        env = JumpBlockEnv(curriculum=curriculum)
        for seed in range(12):
            _, info = env.reset(seed=seed)
            self.assertEqual(info['curriculum_stage'], 0)
            self.assertFalse(info['is_original_tutorial'])
        self.assertEqual(curriculum.stage, 0)
        rng = np.random.default_rng(42)
        tasks = [sample_task(Curriculum(stage=3), rng)[1] for _ in range(60)]
        self.assertIn('tutorial2', tasks)
        self.assertTrue(any(task.startswith('train:') for task in tasks))


class DirectionIndependentRewardTests(unittest.TestCase):
    def level(self, target_y, gap=128):
        source = Platform('source', 128, 320, kind='spring')
        targets = [Platform(f'target-{i}', 192+gap+i*64, target_y) for i in range(3)]
        return Level(0, 'reward test', '', [source]+targets, [], [],
                     (160, 280), (880, 0, 64, 64), height=832)

    def drop_on(self, env, block_id):
        block = next(p for p in env.world.platforms if p.id == block_id)
        env.world.ball.x = block.x+block.w/2
        env.world.ball.y = block.y-env.world.physics.radius-.001
        env.world.ball.vy = 20.
        return env.step(1)[1]

    def test_higher_lower_and_sideways_targets_have_identical_first_landing_credit(self):
        for target_y in (192, 320, 384):
            with self.subTest(target_y=target_y):
                env = JumpBlockEnv(level=self.level(target_y), frame_skip=1)
                env.reset()
                self.assertEqual(self.drop_on(env, 'source'), 0)
                self.assertEqual(self.drop_on(env, 'target-0'), 10)
                self.assertEqual(self.drop_on(env, 'target-1'), 0)
                self.assertEqual(self.drop_on(env, 'source'), 0)
                self.assertEqual(self.drop_on(env, 'target-2'), 0)

    def test_connected_tiles_are_not_separate_achievements(self):
        env = JumpBlockEnv(level=self.level(320, gap=0), frame_skip=1)
        env.reset()
        self.assertEqual(len(env.sections), 0)
        self.drop_on(env, 'source')
        self.assertEqual(self.drop_on(env, 'target-0'), 0)

    def test_moving_decks_only_join_tiles_with_the_same_motion(self):
        blocks = [Platform('a', 64, 320, kind='moving', travel=128),
                  Platform('b', 128, 320, kind='moving', travel=128),
                  Platform('c', 192, 320)]
        groups = connected_components(blocks)
        self.assertEqual(sorted(len(g) for g in groups), [1, 2])

    def test_two_springs_in_one_connected_deck_cannot_double_pay(self):
        level = self.level(320)
        level.platforms.insert(1, Platform('second-source', 192, 320, kind='spring'))
        env = JumpBlockEnv(level=level, frame_skip=1)
        env.reset()
        self.assertEqual(len(env.sections), 1)
        self.drop_on(env, 'source')
        self.assertEqual(self.drop_on(env, 'target-0'), 10)
        self.drop_on(env, 'second-source')
        self.assertEqual(self.drop_on(env, 'target-1'), 0)


if __name__ == '__main__':
    unittest.main()
