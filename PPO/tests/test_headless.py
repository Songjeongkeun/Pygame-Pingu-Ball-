import unittest
from unittest.mock import patch

from PPO.train import parse_args
from PPO.runtime import DutyCycleLimiter


class HeadlessDefaultsTests(unittest.TestCase):
    def test_report_cannot_be_generated_before_training_finishes(self):
        import json
        import tempfile
        from pathlib import Path
        from PPO.report import create_report
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for status in (None, 'interrupted', 'stopped'):
                if status is not None:
                    (root/'status.json').write_text(json.dumps({'status': status}))
                with self.assertRaisesRegex(ValueError, '완료'):
                    create_report(root)
                self.assertFalse((root/'report').exists())

    def test_default_is_cooler_headless_200000_with_post_training_report(self):
        args = parse_args([])
        self.assertTrue(args.headless)
        self.assertTrue(args.report)
        self.assertEqual(args.timesteps, 200_000)
        self.assertEqual(args.cpu_duty_cycle, .5)
        self.assertFalse(parse_args(['--live-view']).headless)

    def test_invalid_cpu_fraction_is_rejected(self):
        for fraction in ('0', '-1', '1.1', 'nan', 'inf'):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                parse_args(['--cpu-duty-cycle', fraction])

    def test_pacing_waits_without_advancing_simulation_or_random_numbers(self):
        clock = [0.]
        slept = []
        def sleep(seconds):
            slept.append(seconds)
            clock[0] += seconds
        with patch('PPO.runtime.time.monotonic', side_effect=lambda: clock[0]), \
                patch('PPO.runtime.time.sleep', side_effect=sleep):
            limiter = DutyCycleLimiter(.5)
            clock[0] = .2
            limiter.pace()
            self.assertAlmostEqual(sum(slept), .2)
            self.assertAlmostEqual(clock[0], .4)
            self.assertTrue(all(seconds <= .1 for seconds in slept))
            limiter.pace()
            self.assertAlmostEqual(sum(slept), .2)

    def test_parameter_summary_reads_real_weights_without_sampling(self):
        import torch
        from types import SimpleNamespace
        from PPO.policy_stats import parameter_diagnostics
        policy = torch.nn.Module()
        policy.action_net = torch.nn.Linear(2, 3)
        with torch.no_grad():
            policy.action_net.weight.fill_(2.)
            policy.action_net.bias.copy_(torch.tensor([-1., 0., 1.]))
        rng = torch.random.get_rng_state().clone()
        result = parameter_diagnostics(SimpleNamespace(policy=policy))
        self.assertEqual(result['parameter_count'], 9)
        self.assertEqual(result['parameter_tensors'], 2)
        self.assertAlmostEqual(result['weight_mean'], 12/9, places=6)
        self.assertAlmostEqual(result['weight_l2'], 26**.5, places=6)
        self.assertEqual(result['actor_bias_left'], -1.)
        self.assertEqual(result['actor_bias_right'], 1.)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
