"""torch를 불러오지 않는 하위 프로세스 병렬 환경.

SB3의 SubprocVecEnv는 하위 프로세스마다 stable_baselines3와 torch를 불러온다. Windows에서
CUDA용 torch는 프로세스마다 DLL을 수 GB씩 예약해, 환경 14개 + 평가 환경을 띄우면 페이징 파일
부족(WinError 1455)으로 실패했다. 게임 시뮬레이션에는 torch가 필요 없으므로 하위 프로세스는
이 모듈과 tutorial_4.env만 불러온다. 학습 프로세스 쪽 클래스는 train.py의 WorkerVecEnv다.

주의: spawn 방식은 하위 프로세스에서 실행 모듈(__main__)을 다시 불러온다. 그래서 학습은
`python -m tutorial_4 ...`(tutorial_4/__main__.py, import가 __name__ 검사 안에 있음)으로 실행한다.
"""
from __future__ import annotations

import multiprocessing as mp
import os


def worker(remote, parent_remote, kwargs):
    parent_remote.close()
    from tutorial_4.env import Stage4CommonEnv  # torch 없이 게임·환경만 불러온다
    env = Stage4CommonEnv(**kwargs)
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
                obs, _ = env.reset()
                remote.send(obs)
            elif cmd == 'close':
                break
            else:
                raise ValueError(cmd)
    finally:
        env.close()
        remote.close()


def start_workers(kwargs_list):
    """환경마다 하위 프로세스 하나를 띄우고 (프로세스, 파이프) 목록을 반환한다."""
    # 하위 프로세스는 환경 변수를 물려받는다. numpy(OpenBLAS)가 CPU 수만큼 스레드 버퍼를
    # 미리 잡아 프로세스마다 수백 MB를 쓰므로, 시뮬레이션 프로세스는 1스레드로 제한한다.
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
