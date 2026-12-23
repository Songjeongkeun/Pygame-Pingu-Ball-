"""2번 실험 환경이 팀 환경과 완전히 같고, PPO 설정이 4번 실험과 같은지 확인한다."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from rl.milestone_env import MilestoneEnv
from tutorial_2_long.env import Stage2TeamEnv

PROJECT = Path(__file__).resolve().parents[2]


class TeamEnvTest(unittest.TestCase):
    def test_identical_to_team_env(self):
        """같은 행동이면 관측, 보상, 종료, 기록이 모두 같다."""
        mine, team = Stage2TeamEnv(repeat=12), MilestoneEnv(stage=2, limit=180., repeat=12)
        rng = np.random.default_rng(0)
        crossed = 0
        for episode in range(40):
            np.testing.assert_array_equal(mine.reset()[0], team.reset()[0])
            done = False
            while not done:
                # 오른쪽 위주로 움직여 점프 블록 구간까지 가는 판을 섞는다.
                a = int(rng.choice(3, p=(.1, .2, .7)))
                o1, r1, done, t1, i1 = mine.step(a)
                o2, r2, d2, t2, i2 = team.step(a)
                np.testing.assert_array_equal(o1, o2)
                self.assertEqual((r1, done, t1), (r2, d2, t2))
                ball = i1.pop('ball')
                self.assertEqual(len(ball), 2)
                self.assertEqual(json.dumps(i1, default=str), json.dumps(i2, default=str))
            crossed += len(i2['milestones'])
        self.assertGreater(crossed, 0, '점프 블록 구간 보상이 한 번도 검사되지 않았습니다')

    def test_timeout_is_team_rule(self):
        """60초 중단 없이 180초 제한에서만 시간 초과(-25점)로 끝난다."""
        env = Stage2TeamEnv(repeat=12)
        env.reset()
        done, total = False, 0.
        while not done:
            _, r, done, _, info = env.step(1)
            total += r
        self.assertAlmostEqual(info['seconds'], 180., places=6)
        self.assertAlmostEqual(total, -.25)

    def test_worker_module_does_not_import_torch(self):
        code = "import sys, tutorial_2_long.env; assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=PROJECT, check=True)


class SettingsTest(unittest.TestCase):
    def test_same_ppo_settings_as_stage4(self):
        """기록된 4번 최종 실험의 인자와 2번 기본값을 비교한다."""
        import argparse
        from unittest import mock
        from tutorial_2_long import train
        with mock.patch.object(train, 'run_train') as run, \
                mock.patch.object(sys, 'argv', ['x', 'train', '--device', 'cuda']):
            train.cli()
        mine = vars(run.call_args.args[0])
        path = PROJECT / 'tutorial_4/results/seed_0/config.json'
        if not path.exists():
            self.skipTest('4번 결과 파일 없음')
        stage4 = json.loads(path.read_text(encoding='utf-8'))['arguments']
        for key in set(mine) - {'func', 'root', 'command'}:
            self.assertEqual(mine[key], stage4[key], key)


if __name__ == '__main__':
    unittest.main()
