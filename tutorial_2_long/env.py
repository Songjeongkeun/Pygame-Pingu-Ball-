"""팀 MilestoneEnv(stage=2)를 그대로 쓰는 환경과 torch 없는 병렬 실행.

관측, 행동 3개, 물리, 보상, 시작 위치, 180초 제한을 모두 팀 환경 그대로 둔다.
덧붙이는 것은 분석용 기록(공 위치) 하나이며 학습에는 쓰이지 않는다.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import gymnasium as gym

from rl.milestone_env import MilestoneEnv

STAGE = 2


class Stage2TeamEnv(gym.Wrapper):
    """보상과 관측은 팀 값 그대로 통과시키고 info에 공 위치만 더한다."""

    def __init__(self, repeat: int = 12, limit: float = 180.):
        super().__init__(MilestoneEnv(stage=STAGE, limit=limit, repeat=int(repeat)))

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        ball = self.unwrapped.world.ball
        return obs, reward, done, truncated, dict(info, ball=(float(ball.x), float(ball.y)))


def worker(remote, parent_remote, kwargs):
    parent_remote.close()
    env = Stage2TeamEnv(**kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                obs, reward, terminated, truncated, info = env.step(int(data))
                done = bool(terminated or truncated)
                if done:
                    info['terminal_observation'] = obs
                    obs, _ = env.reset()
                remote.send((obs, reward, done, info))
            elif cmd == 'reset':
                remote.send(env.reset()[0])
            elif cmd == 'close':
                break
            else:
                raise ValueError(cmd)
    finally:
        env.close()
        remote.close()


def start_workers(kwargs_list):
    """환경마다 하위 프로세스 하나를 띄운다. 시뮬레이션 프로세스는 1스레드로 제한한다."""
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    ctx = mp.get_context('spawn')
    procs, remotes = [], []
    for kwargs in kwargs_list:
        parent, child = ctx.Pipe()
        p = ctx.Process(target=worker, args=(child, parent, kwargs), daemon=True)
        p.start()
        child.close()
        procs.append(p)
        remotes.append(parent)
    return procs, remotes
