"""튜토리얼 4(상하 이동 리프트) 팀 공통 규격 PPO 학습·평가.

팀 MilestoneEnv의 관측·행동 3개·물리를 그대로 쓰고, 팀 특징 추출기(MilestoneExtractor)와
MilestonePPO 클래스를 사용한다. 학습한 모델은 팀 도구에서 그대로 불러올 수 있다.

명령 (프로젝트 루트에서, 반드시 `-m tutorial_4`로 실행):
    python -m tutorial_4 bench --n-envs 8
    python -m tutorial_4 smoke
    python -m tutorial_4 train --seed 0 --device cuda
    python -m tutorial_4 evaluate --model tutorial_4/results/seed_0/selected.zip --episodes 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from rl.five_models import action_probs
from rl.milestone_models import MilestoneExtractor, MilestonePPO
from tutorial_4.env import StartMix, Stage4Bonus, Stage4CommonEnv
from tutorial_4.vec import start_workers

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parent
DEFAULT_ROOT = PACKAGE / 'results'


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float), encoding='utf-8')


def sources():
    """학습에 쓰인 코드 해시. 결과와 코드 버전을 함께 남긴다."""
    files = [p for folder in ('pingu_ball', 'rl', 'tutorial_4') for p in (PROJECT / folder).glob('*.py')]
    return {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


class WorkerVecEnv(VecEnv):
    """tutorial_4.vec의 torch 없는 하위 프로세스로 환경을 돌리는 SB3 VecEnv."""

    def __init__(self, kwargs_list):
        probe = Stage4CommonEnv(**kwargs_list[0])
        super().__init__(len(kwargs_list), probe.observation_space, probe.action_space)
        probe.close()
        self.procs, self.remotes = start_workers(kwargs_list)
        self.closed = False

    def reset(self):
        for r in self.remotes:
            r.send(('reset', None))
        return np.stack([r.recv() for r in self.remotes]).astype(np.float32)

    def step_async(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(('step', int(a)))

    def step_wait(self):
        results = [r.recv() for r in self.remotes]
        obs, rewards, dones, infos = zip(*results)
        return (np.stack(obs).astype(np.float32), np.asarray(rewards, dtype=np.float32),
                np.asarray(dones, dtype=bool), list(infos))

    def close(self):
        if self.closed:
            return
        for r in self.remotes:
            try:
                r.send(('close', None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.closed = True

    def get_attr(self, attr_name, indices=None):
        if attr_name == 'render_mode':  # SB3 VecEnv 초기화에서 묻는다. 화면 출력은 없다.
            return [None] * self.num_envs
        raise NotImplementedError(f'WorkerVecEnv는 get_attr({attr_name})를 지원하지 않습니다')

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError('WorkerVecEnv는 set_attr를 지원하지 않습니다')

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError('WorkerVecEnv는 env_method를 지원하지 않습니다')

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def make_vec(n, repeat, bonus, subproc=True, starts=None, seed=None, cutoff=0.):
    """starts를 주지 않으면 원래 시작점만 쓴다(평가용)."""
    kwargs = [dict(repeat=repeat, bonus=bonus, starts=starts, cutoff=cutoff,
                   seed=None if seed is None else seed * 1000 + i) for i in range(n)]
    if subproc and n > 1:
        return WorkerVecEnv(kwargs)
    return DummyVecEnv([(lambda k=k: Stage4CommonEnv(**k)) for k in kwargs])


# ----- 평가 --------------------------------------------------------------------------
def evaluate(model, *, episodes, seed, repeat, n_envs=8, greedy=False, bonus=None):
    """정책 확률에서 행동을 표본 추출해 평가한다(팀 주 평가 방식). greedy=True는 별도 진단."""
    was_training = model.policy.training
    model.policy.set_training_mode(False)
    n = max(1, min(n_envs, episodes))
    vec = make_vec(n, repeat, bonus or Stage4Bonus(), subproc=n > 1)
    rows, entropies, counts = [], [], np.zeros(3, dtype=np.int64)
    try:
        rngs = [np.random.default_rng(seed + i * 104729) for i in range(n)]
        remaining = [episodes // n + int(i < episodes % n) for i in range(n)]
        obs = vec.reset()
        while sum(remaining):
            probs = action_probs(model, obs)
            actions = []
            for i, (rng, p) in enumerate(zip(rngs, probs)):
                p = p / p.sum()
                a = int(p.argmax()) if greedy else int(rng.choice(3, p=p))
                actions.append(a)
                if remaining[i]:
                    entropies.append(float(-(p * np.log(p.clip(1e-12))).sum()))
                    counts[a] += 1
            obs, _, dones, infos = vec.step(np.asarray(actions))
            for i in range(n):
                if dones[i] and remaining[i]:
                    rows.append({k: v for k, v in infos[i].items()
                                 if k not in ('terminal_observation', 'TimeLimit.truncated')})
                    remaining[i] -= 1
    finally:
        vec.close()
        model.policy.set_training_mode(was_training)
    return dict(episodes=len(rows), seed=seed, mode='greedy' if greedy else 'sampled',
                **statistics(rows), mean_entropy=float(np.mean(entropies)),
                action_counts=counts.tolist())


def statistics(rows):
    wins = [r['seconds'] for r in rows if r['success']]
    fails = [r for r in rows if not r['success']]
    return dict(
        successes=len(wins), success_rate=len(wins) / len(rows),
        lift_rate=float(np.mean([r['lift_first'] for r in rows])),
        lift_high_rate=float(np.mean([r['lift_high'] for r in rows])),
        milestone_rate=float(np.mean([bool(r['milestones']) for r in rows])),
        mean_seconds=float(np.mean([r['seconds'] for r in rows])),
        mean_success_seconds=float(np.mean(wins)) if wins else None,
        mean_team_return=float(np.mean([r['episode_return'] for r in rows])),
        mean_shaped_return=float(np.mean([r['shaped_return'] for r in rows])),
        failures=dict(Counter(r['reason'] for r in fails)),
        # 실패 위치: 이전 실험 기록에 없던 정보. 원인 분석용.
        failure_positions=[dict(reason=r['reason'], seconds=round(r['seconds'], 3),
                                x=round(r['ball'][0], 1), y=round(r['ball'][1], 1),
                                lift_first=r['lift_first'], lift_high=r['lift_high'])
                           for r in fails][:50])


def score(ev):
    """클리어를 우선하고, 동률이면 리프트 진행도와 시간을 비교한다."""
    return (ev['success_rate'], ev['lift_high_rate'], ev['lift_rate'],
            -(ev['mean_success_seconds'] or 180.))


# ----- 학습 -------------------------------------------------------------------------
class Monitor(BaseCallback):
    def __init__(self, folder: Path, args, bonus):
        super().__init__()
        self.folder, self.args, self.bonus = folder, args, bonus
        self.ticks = self.episodes = self.wins = 0
        self.next_eval = 0
        self.best = None
        self.rows = []
        self.recent = []
        self.started = time.perf_counter()
        self.log = (folder / 'episodes.jsonl').open('a', encoding='utf-8', buffering=1)

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            self.ticks += info['tick_delta']
            if done:
                self.episodes += 1
                self.wins += int(info['success'])
                row = dict(start=info['start'], success=info['success'], reason=info['reason'],
                           seconds=round(info['seconds'], 3), lift_first=info['lift_first'],
                           lift_high=info['lift_high'], milestones=info['milestones'],
                           team_return=info['episode_return'], shaped_return=info['shaped_return'],
                           ball=info['ball'], ticks=self.ticks, decisions=self.model.num_timesteps)
                self.recent = (self.recent + [row])[-200:]
                self.log.write(json.dumps(row, ensure_ascii=False) + '\n')
        return self.ticks < self.args.tick_budget

    def checkpoint(self, model):
        ev = evaluate(model, episodes=self.args.eval_count, seed=11000 + self.args.seed,
                      repeat=self.args.repeat, n_envs=self.args.n_envs, bonus=self.bonus)
        if self.best is None or score(ev) > tuple(self.best['score']):
            self.best = dict(score=score(ev), decisions=model.num_timesteps, ticks=self.ticks,
                             evaluation=ev)
            model.save(self.folder / 'best_success')
            write(self.folder / 'best_success_validation.json', self.best)
        model.save(self.folder / 'latest')
        # 학습 통계는 원래 시작점에서 시작한 판만 센다. 커리큘럼 판은 따로 본다.
        recent = [r for r in self.recent if r['start'] == 'original'][-100:]
        lift_runs = [r for r in self.recent if r['start'] == 'lift'][-100:]
        diag = {k: float(v) for k, v in model.logger.name_to_value.items()
                if k.startswith('train/') and np.isscalar(v) and np.isfinite(v)}
        row = dict(decisions=model.num_timesteps, physics_ticks=self.ticks,
                   simulated_hours=self.ticks / 120 / 3600, episodes=self.episodes,
                   training_successes=self.wins,
                   recent_train_success=float(np.mean([r['success'] for r in recent])) if recent else 0.,
                   recent_train_lift=float(np.mean([r['lift_first'] for r in recent])) if recent else 0.,
                   recent_train_lift_high=float(np.mean([r['lift_high'] for r in recent])) if recent else 0.,
                   recent_lift_start_success=float(np.mean([r['success'] for r in lift_runs])) if lift_runs else None,
                   entropy_coefficient=model.ent_coef,
                   learning_rate=float(model.lr_schedule(1.)),
                   validation={k: v for k, v in ev.items() if k != 'failure_positions'},
                   diagnostics=diag, elapsed_seconds=time.perf_counter() - self.started)
        self.rows.append(row)
        write(self.folder / 'metrics.json', self.rows)
        write(self.folder / 'live.json', row)
        model.logger.dump(step=model.num_timesteps)
        print(json.dumps(dict(
            step=model.num_timesteps, ticks=self.ticks, hours=round(row['simulated_hours'], 2),
            elapsed_min=round(row['elapsed_seconds'] / 60, 1), train_win=round(row['recent_train_success'], 3),
            train_lift=round(row['recent_train_lift'], 3), train_high=round(row['recent_train_lift_high'], 3),
            liftstart_win=row['recent_lift_start_success'],
            val=ev['success_rate'], val_lift=ev['lift_rate'], val_high=ev['lift_high_rate'],
            val_actions=ev['action_counts'], entropy=round(ev['mean_entropy'], 3),
            ent_coef=round(model.ent_coef, 4), lr=float(f'{model.lr_schedule(1.):.2e}')),
            ensure_ascii=False), flush=True)

    def adjust(self, model):
        """PPO 업데이트마다 학습률과 탐색 보너스를 조정한다.

        3차 시도(고정 학습률 3e-4, 검증 20판 기준 탐색 감소)는 검증 성공률이 90%→30%→90%→0%로
        흔들렸다. 그래서
        - 학습률은 물리 틱 진행률에 따라 lr → lr_final로 직선 감소한다.
        - 탐색 보너스는 최근 학습 판(원래 시작점 100판) 성공률이 30%→70%로 오를수록
          ent_start → ent_min으로 줄이고, 성공률이 떨어져도 다시 키우지 않는다.
        """
        a = self.args
        frac = min(1., self.ticks / a.tick_budget)
        lr = a.lr + (a.lr_final - a.lr) * frac
        model.lr_schedule = lambda _progress, value=lr: value
        recent = [r['success'] for r in self.recent if r['start'] == 'original'][-100:]
        if len(recent) >= 50:
            level = min(1., max(0., (float(np.mean(recent)) - .3) / .4))
            model.ent_coef = min(model.ent_coef, a.ent_start - (a.ent_start - a.ent_min) * level)

    def after_update(self, model):
        self.adjust(model)
        if self.ticks >= self.next_eval:
            self.checkpoint(model)
            self.next_eval = (self.ticks // self.args.eval_every + 1) * self.args.eval_every


def make_model(vec, args):
    model = MilestonePPO(
        'MlpPolicy', vec, seed=args.seed, device=args.device, verbose=0,
        gamma=args.gamma, learning_rate=args.lr, gae_lambda=args.gae_lambda,
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        clip_range=args.clip_range, target_kl=args.target_kl,
        ent_coef=args.ent_start, vf_coef=.5, max_grad_norm=.5,
        policy_kwargs=dict(features_extractor_class=MilestoneExtractor,
                           net_arch=dict(pi=[128, 128], vf=[128, 128])))
    # 처음에는 세 행동을 같은 확률로 고르게 한다(팀 후속 실험과 같은 초기화).
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model


def bonus_from(args):
    return Stage4Bonus(lift_first=args.lift_first, lift_high=args.lift_high,
                       high_y=args.high_y, approach=args.approach, gap=args.gap,
                       goal_approach=args.goal_approach, finish_time_cost=args.finish_time_cost)


def run_train(args):
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA를 사용할 수 없습니다. --device cpu로 실행하거나 CUDA용 torch를 설치하세요.')
    folder = (args.root / f'seed_{args.seed}').resolve()
    if (folder / 'config.json').exists():
        raise SystemExit(f'이미 결과가 있습니다: {folder}  (다른 --root 또는 --seed를 쓰세요)')
    folder.mkdir(parents=True)
    torch.set_num_threads(max(1, args.torch_threads))
    bonus = bonus_from(args)
    starts = StartMix(original=args.start_original, edge=args.start_edge, lift=args.start_lift,
                      finish=args.start_finish)
    vec = make_vec(args.n_envs, args.repeat, bonus, starts=starts, seed=args.seed, cutoff=args.train_cutoff)
    model = make_model(vec, args)
    model.set_logger(configure(str(folder), ['csv']))
    config = dict(stage=4, algorithm='ppo', spec='team MilestoneEnv observation + 3 actions + original physics',
                  from_scratch=True, previous_weights=None, limit=180.,
                  reward=dict(team=dict(success=100, failure_or_timeout=-25, lift_to_finish=10),
                              personal=asdict(bonus), learning_scale=.01),
                  training_starts=asdict(starts), evaluation_start='original only',
                  training_cutoff_seconds=args.train_cutoff, evaluation_limit_seconds=180.,
                  model_device=str(model.device),
                  gpu=torch.cuda.get_device_name(0) if model.device.type == 'cuda' else None,
                  torch=torch.__version__, sources=sources(),
                  arguments={k: (str(v) if isinstance(v, Path) else v)
                             for k, v in vars(args).items() if k != 'func'})
    write(folder / 'config.json', config)
    print(json.dumps(dict(folder=str(folder), device=config['model_device'], gpu=config['gpu'],
                          n_envs=args.n_envs, repeat=args.repeat, tick_budget=args.tick_budget),
                     ensure_ascii=False), flush=True)
    monitor = Monitor(folder, args, bonus)
    model.after_update = monitor.after_update
    try:
        monitor.checkpoint(model)
        monitor.next_eval = args.eval_every
        model.learn(total_timesteps=10 ** 12, callback=monitor, log_interval=None)
        monitor.checkpoint(model)
    finally:
        monitor.log.close()
        model.logger.close()
        vec.close()
    finalize(folder, args, bonus, monitor)


def finalize(folder, args, bonus, monitor):
    """별도 검증 50판으로 저장본을 고르고, 그와 다른 난수의 시험 100판으로 최종 평가한다."""
    candidates = []
    for name in ('best_success', 'latest'):
        path = folder / f'{name}.zip'
        model = MilestonePPO.load(path, device=args.device)
        ev = evaluate(model, episodes=50, seed=3510000 + args.seed, repeat=args.repeat,
                      n_envs=args.n_envs, bonus=bonus)
        candidates.append(dict(name=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               validation=ev, score=score(ev)))
    chosen = max(candidates, key=lambda c: c['score'])
    selected = MilestonePPO.load(folder / f"{chosen['name']}.zip", device=args.device)
    selected.save(folder / 'selected')
    final = evaluate(selected, episodes=args.test_count, seed=910000 + args.seed,
                     repeat=args.repeat, n_envs=args.n_envs, bonus=bonus)
    greedy = evaluate(selected, episodes=4, seed=1910000 + args.seed, repeat=args.repeat,
                      n_envs=4, greedy=True, bonus=bonus)
    summary = dict(selected=chosen['name'], candidates=candidates, final_test=final,
                   greedy_diagnostic=greedy, decisions=monitor.model.num_timesteps,
                   physics_ticks=monitor.ticks, simulated_hours=monitor.ticks / 120 / 3600,
                   episodes=monitor.episodes, training_successes=monitor.wins,
                   elapsed_seconds=time.perf_counter() - monitor.started,
                   final_test_used_for_selection=False, sources_after=sources())
    write(folder / 'summary.json', summary)
    print(json.dumps(dict(FINAL=True, selected=chosen['name'],
                          selection_success=chosen['validation']['success_rate'],
                          test_success=final['success_rate'], test_lift=final['lift_rate'],
                          test_high=final['lift_high_rate'], failures=final['failures']),
                     ensure_ascii=False), flush=True)


# ----- 보조 명령 ---------------------------------------------------------------------
def run_evaluate(args):
    model = MilestonePPO.load(args.model, device=args.device)
    ev = evaluate(model, episodes=args.episodes, seed=args.eval_seed, repeat=args.repeat,
                  n_envs=args.n_envs, greedy=args.greedy)
    if args.output:
        write(args.output, ev)
    print(json.dumps({k: v for k, v in ev.items() if k != 'failure_positions'}, ensure_ascii=False, indent=1))


def run_bench(args):
    """무작위 행동으로 환경 처리 속도(물리 틱/초)를 잰다."""
    vec = make_vec(args.n_envs, args.repeat, Stage4Bonus())
    rng = np.random.default_rng(0)
    vec.reset()
    ticks, start = 0, time.perf_counter()
    while time.perf_counter() - start < args.seconds:
        _, _, _, infos = vec.step(rng.integers(0, 3, size=args.n_envs))
        ticks += sum(i['tick_delta'] for i in infos)
    elapsed = time.perf_counter() - start
    vec.close()
    print(json.dumps(dict(n_envs=args.n_envs, repeat=args.repeat, ticks_per_second=round(ticks / elapsed),
                          game_seconds_per_second=round(ticks / elapsed / 120, 1)), ensure_ascii=False))


def run_smoke(args):
    """학습 없이 몇 판을 진행해 환경·보상 기록이 정상인지 본다."""
    env = Stage4CommonEnv(repeat=args.repeat)
    rng = np.random.default_rng(args.eval_seed)
    for ep in range(args.episodes):
        env.reset()
        total, done = 0., False
        while not done:
            _, r, done, _, info = env.step(int(rng.integers(0, 3)))
            total += r * 100
        assert abs(total - info['shaped_return']) < 1e-6, (total, info['shaped_return'])
        print(json.dumps(dict(episode=ep, success=info['success'], reason=info['reason'],
                              seconds=round(info['seconds'], 2), lift=info['lift_first'],
                              high=info['lift_high'], team_return=info['episode_return'],
                              shaped_return=info['shaped_return']), ensure_ascii=False))
    print('[SMOKE PASS]')


def cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def common(c):
        c.add_argument('--repeat', type=int, default=12, help='행동 하나를 유지할 물리 틱 수 (120Hz, 12=0.1초)')
        c.add_argument('--n-envs', type=int, default=8)
        c.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    t = sub.add_parser('train')
    common(t)
    t.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--tick-budget', type=int, default=24_000_000, help='실제 물리 틱 목표 (120틱=게임 1초)')
    t.add_argument('--eval-every', type=int, default=1_000_000)
    t.add_argument('--eval-count', type=int, default=20)
    t.add_argument('--test-count', type=int, default=100)
    t.add_argument('--gamma', type=float, default=1., help='1 미만이면 180초 제한 감점(-25)이 할인되어 기다리기만 하는 정책이 생긴다(5차 시도)')
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--lr-final', type=float, default=3e-5, help='학습 끝의 학습률 (직선 감소)')
    t.add_argument('--gae-lambda', type=float, default=.98)
    t.add_argument('--n-steps', type=int, default=256)
    t.add_argument('--batch-size', type=int, default=512)
    t.add_argument('--n-epochs', type=int, default=5)
    t.add_argument('--clip-range', type=float, default=.2)
    t.add_argument('--target-kl', type=float, default=.03)
    t.add_argument('--ent-start', type=float, default=.03)
    t.add_argument('--ent-min', type=float, default=.005)
    t.add_argument('--lift-first', type=float, default=10.)
    t.add_argument('--lift-high', type=float, default=10.)
    t.add_argument('--high-y', type=float, default=334.)
    t.add_argument('--approach', type=float, default=0.)
    t.add_argument('--gap', type=float, default=10., help='높은 리프트에서 틈 건너기 보상 (최대 점수)')
    t.add_argument('--goal-approach', type=float, default=.02, help='도착 발판 위 이글루 접근 포텐셜 (점/px)')
    # 8차 시도 시드 1에서 함정이 되었다: 이글루까지 가는 법을 모르는 정책에게는 도착 발판에 착지해
    # 감점을 받다 -25점으로 끝나는 것보다 착지 전에 되돌아가 떨어지는 편이 나았다. 60초 중단이
    # 꾸물거림을 막으므로 기본값은 0(사용 안 함)이다.
    t.add_argument('--finish-time-cost', type=float, default=0., help='도착 발판 위 시간 감점 (점/행동)')
    t.add_argument('--train-cutoff', type=float, default=60., help='학습 판 중단 시간(초, -25점). 평가는 180초')
    t.add_argument('--start-original', type=float, default=.35, help='학습 판 중 원래 시작점 비율')
    t.add_argument('--start-edge', type=float, default=.2, help='시작 발판 오른쪽 끝 비율')
    t.add_argument('--start-lift', type=float, default=.25, help='리프트 위 비율')
    t.add_argument('--start-finish', type=float, default=.2, help='도착 발판 왼쪽 끝 비율')
    t.add_argument('--torch-threads', type=int, default=1)
    t.set_defaults(func=run_train)

    e = sub.add_parser('evaluate')
    common(e)
    e.add_argument('--model', type=Path, required=True)
    e.add_argument('--episodes', type=int, default=100)
    e.add_argument('--eval-seed', type=int, default=120000)
    e.add_argument('--greedy', action='store_true')
    e.add_argument('--output', type=Path)
    e.set_defaults(func=run_evaluate)

    b = sub.add_parser('bench')
    common(b)
    b.add_argument('--seconds', type=float, default=20.)
    b.set_defaults(func=run_bench)

    s = sub.add_parser('smoke')
    common(s)
    s.add_argument('--episodes', type=int, default=5)
    s.add_argument('--eval-seed', type=int, default=0)
    s.set_defaults(func=run_smoke)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    cli()
