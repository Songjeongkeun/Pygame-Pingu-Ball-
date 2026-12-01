"""Training and automatic evaluation must never substitute practice maps."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PPO.config import TrainConfig
from PPO.env import JumpBlockEnv
from PPO.map_info import make_training_level
from PPO.train import main


class TutorialOnlyTests(unittest.TestCase):
    def test_default_resets_keep_the_entire_original_map(self):
        self.assertFalse(TrainConfig().use_curriculum)
        expected = make_training_level()
        env = JumpBlockEnv()
        try:
            with patch('PPO.curriculum.sample_task', side_effect=AssertionError('practice map')):
                for seed in range(20):
                    _, info = env.reset(seed=seed)
                    self.assertEqual(env.level, expected)
                    self.assertEqual(info['task_id'], 'tutorial2')
                    self.assertTrue(info['is_original_tutorial'])
                    self.assertEqual(info['sections_total'], 3)
        finally:
            env.close()

    def test_training_evaluation_and_resume_only_use_tutorial_two(self):
        expected = make_training_level()
        constructed = []

        def original_env(**kwargs):
            env = JumpBlockEnv(**kwargs)
            self.assertIsNone(env.curriculum)
            self.assertEqual(env.level, expected)
            constructed.append(env)
            return env

        with tempfile.TemporaryDirectory() as folder:
            args = ['--headless', '--timesteps', '32', '--n-envs', '2',
                    '--n-steps', '8', '--batch-size', '8', '--epochs', '1',
                    '--eval-freq', '16', '--eval-episodes', '1', '--output', folder,
                    '--cpu-duty-cycle', '1', '--no-report']
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch('PPO.env.JumpBlockEnv', side_effect=original_env), \
                    patch('PPO.callbacks.JumpBlockEnv', side_effect=original_env), \
                    patch('PPO.curriculum.sample_task', side_effect=AssertionError('practice map')), \
                    patch('PPO.curriculum.practice_level', side_effect=AssertionError('practice map')):
                self.assertEqual(main(args), 0)
                first = next(Path(folder).iterdir())
                self.assertEqual(main(args + ['--resume', str(first/'final_model.zip')]), 0)
            # Each run constructs 2 training envs and independent evaluation envs.
            self.assertGreater(len(constructed), 4)
            runs = sorted(Path(folder).iterdir())
            self.assertEqual(len(runs), 2)
            for run in runs:
                config = json.loads((run/'config.json').read_text())
                self.assertEqual(config['training_map'], 'tutorial2')
                self.assertEqual(config['evaluation_map'], 'tutorial2')
                self.assertFalse(config['training']['use_curriculum'])
                self.assertTrue(config['shaping']['enabled'])
                self.assertEqual(config['shaping']['height'], .5)
                self.assertEqual(config['shaping']['alignment'], .5)
                self.assertTrue((run/'reward_events.csv').is_file())
                self.assertEqual(config['training']['learning_rate'], .0001)
                self.assertEqual(config['training']['gamma'], 1.)
                self.assertFalse((run/'curriculum.json').exists())
                self.assertTrue((run/'final_model.zip').is_file())
                metrics = json.loads((run/'best/metrics.json').read_text())
                self.assertEqual(set(metrics['suites']), {'tutorial2'})
                self.assertTrue(all(r['task_id'] == 'tutorial2'
                                    for r in metrics['episodes']['tutorial2']))
                with (run/'evaluations.csv').open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertTrue(rows)
                self.assertEqual({row['domain'] for row in rows}, {'tutorial2'})
            self.assertEqual(json.loads((runs[0]/'status.json').read_text())['steps'], 32)
            self.assertEqual(json.loads((runs[1]/'status.json').read_text())['steps'], 64)

    def test_practice_trained_checkpoint_cannot_enter_tutorial_only_run(self):
        from dataclasses import asdict
        from PPO.config import RewardConfig
        from PPO.observations import OBSERVATION_SCHEMA
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root/'final_model.zip'
            model.touch()
            (root/'config.json').write_text(json.dumps({
                'observation_schema': OBSERVATION_SCHEMA,
                'training': {**TrainConfig().to_dict(), 'use_curriculum': True},
                'rewards': asdict(RewardConfig()),
            }))
            with self.assertRaisesRegex(ValueError, '다른 연습 맵'):
                main(['--headless', '--resume', str(model)])


if __name__ == '__main__':
    unittest.main()
