"""튜토리얼 2 개인 실험: 팀 보상·원래 시작점 그대로, 학습량과 PPO 설정만 바꾼 학습·평가.

PPO 생성(make_model), 학습률 감소와 탐색 보너스 조정(Monitor.adjust)은 4번 맵 실험의 코드를
그대로 불러와 두 실험의 설정을 같게 한다. 다른 점은 4번 전용 보상, 시작 위치 섞기,
학습 판 60초 중단을 쓰지 않는 것이다.

명령 (프로젝트 루트에서):
    python -m tutorial_2_long train --seed 0 --device cuda
    python -m tutorial_2_long evaluate --model tutorial_2_long/results/seed_0/selected.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from rl.five_models import action_probs
from rl.milestone_models import MilestonePPO
from tutorial_2_long.env import Stage2TeamEnv, start_workers
from tutorial_4.train import Monitor as Stage4Monitor
from tutorial_4.train import WorkerVecEnv as Stage4WorkerVecEnv
from tutorial_4.train import make_model, write

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parent
DEFAULT_ROOT = PACKAGE / 'results'
SPRINGS = ('spring-to-middle', 'spring-to-upper', 'spring-to-finish')


def sources():
    files = [p for folder in ('pingu_ball', 'rl', 'tutorial_4', 'tutorial_2_long')
             for p in (PROJECT / folder).glob('*.py')]
    return {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


class WorkerVecEnv(Stage4WorkerVecEnv):
    """통신 방식은 4번과 같고, 하위 프로세스가 만드는 환경만 2번이다."""

    def __init__(self, kwargs_list):
        probe = Stage2TeamEnv(**kwargs_list[0])
        VecEnv.__init__(self, len(kwargs_list), probe.observation_space, probe.action_space)
        probe.close()
        self.procs, self.remotes = start_workers(kwargs_list)
        self.closed = False


def make_vec(n, repeat):
    kwargs = [dict(repeat=repeat) for _ in range(n)]
    if n > 1:
        return WorkerVecEnv(kwargs)
    return DummyVecEnv([lambda: Stage2TeamEnv(**kwargs[0])])


# ----- 평가 --------------------------------------------------------------------------
def evaluate(model, *, episodes, seed, repeat, n_envs=8, greedy=False):
    """정책 확률에서 행동을 표본 추출한다(팀 주 평가 방식). greedy=True는 별도 진단."""
    was_training = model.policy.training
    model.policy.set_training_mode(False)
    n = max(1, min(n_envs, episodes))
    vec = make_vec(n, repeat)
    rows, entropies, counts = [], [], np.zeros(3, dtype=np.int64)
    try:
        rngs = [np.random.default_rng(seed + i * 104729) for i in range(n)]
        remaining = [episodes // n + int(i < episodes % n) for i in range(n)]
        obs = vec.reset()
        while sum(remaining):
            actions = []
            for i, (rng, p) in enumerate(zip(rngs, action_probs(model, obs))):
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
        spring_landing_rate=[float(np.mean([s in r['armed'] for r in rows])) for s in SPRINGS],
        crossing_rate=[float(np.mean([s in r['milestones'] for r in rows])) for s in SPRINGS],
        mean_milestones=float(np.mean([len(r['milestones']) for r in rows])),
        mean_seconds=float(np.mean([r['seconds'] for r in rows])),
        mean_success_seconds=float(np.mean(wins)) if wins else None,
        mean_team_return=float(np.mean([r['episode_return'] for r in rows])),
        failures=dict(Counter(r['reason'] for r in fails)),
        failure_positions=[dict(reason=r['reason'], seconds=round(r['seconds'], 3),
                                x=round(r['ball'][0], 1), y=round(r['ball'][1], 1),
                                armed=r['armed'], milestones=r['milestones']) for r in fails][:50])


def score(ev):
    """클리어를 우선하고, 동률이면 통과한 구간 수와 시간을 비교한다."""
    return (ev['success_rate'], ev['mean_milestones'], -(ev['mean_success_seconds'] or 180.))


# ----- 학습 -------------------------------------------------------------------------
class Monitor(Stage4Monitor):
    """학습률·탐색 조정(adjust)과 검증 간격(after_update)은 4번 코드를 그대로 쓴다."""

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            self.ticks += info['tick_delta']
            if done:
                self.episodes += 1
                self.wins += int(info['success'])
                row = dict(start='original', success=info['success'], reason=info['reason'],
                           seconds=round(info['seconds'], 3), armed=info['armed'],
                           milestones=info['milestones'], team_return=info['episode_return'],
                           ball=info['ball'], ticks=self.ticks, decisions=self.model.num_timesteps)
                self.recent = (self.recent + [row])[-200:]
                self.log.write(json.dumps(row, ensure_ascii=False) + '\n')
        return self.ticks < self.args.tick_budget

    def checkpoint(self, model):
        ev = evaluate(model, episodes=self.args.eval_count, seed=11000 + self.args.seed,
                      repeat=self.args.repeat, n_envs=self.args.n_envs)
        if self.best is None or score(ev) > tuple(self.best['score']):
            self.best = dict(score=score(ev), decisions=model.num_timesteps, ticks=self.ticks,
                             evaluation=ev)
            model.save(self.folder / 'best_success')
            write(self.folder / 'best_success_validation.json', self.best)
        model.save(self.folder / 'latest')
        recent = self.recent[-100:]
        row = dict(decisions=model.num_timesteps, physics_ticks=self.ticks,
                   simulated_hours=self.ticks / 120 / 3600, episodes=self.episodes,
                   training_successes=self.wins,
                   recent_train_success=float(np.mean([r['success'] for r in recent])) if recent else 0.,
                   entropy_coefficient=model.ent_coef, learning_rate=float(model.lr_schedule(1.)),
                   validation={k: v for k, v in ev.items() if k != 'failure_positions'},
                   diagnostics={k: float(v) for k, v in model.logger.name_to_value.items()
                                if k.startswith('train/') and np.isscalar(v) and np.isfinite(v)},
                   elapsed_seconds=time.perf_counter() - self.started)
        self.rows.append(row)
        write(self.folder / 'metrics.json', self.rows)
        write(self.folder / 'live.json', row)
        model.logger.dump(step=model.num_timesteps)
        print(json.dumps(dict(
            ticks=self.ticks, elapsed_min=round(row['elapsed_seconds'] / 60, 1),
            train_win=round(row['recent_train_success'], 3), val=ev['success_rate'],
            val_cross=ev['crossing_rate'], val_sec=round(ev['mean_seconds'], 1),
            val_actions=ev['action_counts'], entropy=round(ev['mean_entropy'], 3),
            ent_coef=round(model.ent_coef, 4), lr=float(f'{model.lr_schedule(1.):.2e}')),
            ensure_ascii=False), flush=True)


def run_train(args):
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA를 사용할 수 없습니다.')
    folder = (args.root / f'seed_{args.seed}').resolve()
    if (folder / 'config.json').exists():
        raise SystemExit(f'이미 결과가 있습니다: {folder}  (다른 --root 또는 --seed를 쓰세요)')
    folder.mkdir(parents=True)
    torch.set_num_threads(max(1, args.torch_threads))
    vec = make_vec(args.n_envs, args.repeat)
    model = make_model(vec, args)
    model.set_logger(configure(str(folder), ['csv']))
    config = dict(stage=2, algorithm='ppo', spec='team MilestoneEnv, unmodified',
                  from_scratch=True, previous_weights=None, limit=180.,
                  reward=dict(team=dict(success=100, failure_or_timeout=-25, per_spring_crossing=10),
                              personal=None, learning_scale=.01),
                  training_start='original only', training_cutoff_seconds=None,
                  model_device=str(model.device),
                  gpu=torch.cuda.get_device_name(0) if model.device.type == 'cuda' else None,
                  torch=torch.__version__, sources=sources(),
                  arguments={k: (str(v) if isinstance(v, Path) else v)
                             for k, v in vars(args).items() if k != 'func'})
    write(folder / 'config.json', config)
    print(json.dumps(dict(folder=str(folder), device=config['model_device'], gpu=config['gpu'],
                          n_envs=args.n_envs, tick_budget=args.tick_budget), ensure_ascii=False), flush=True)
    monitor = Monitor(folder, args, None)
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
    finalize(folder, args, monitor)


def finalize(folder, args, monitor):
    """별도 검증 50판으로 저장본을 고르고, 그와 다른 난수의 시험 100판으로 최종 평가한다."""
    candidates = []
    for name in ('best_success', 'latest'):
        path = folder / f'{name}.zip'
        ev = evaluate(MilestonePPO.load(path, device=args.device), episodes=50,
                      seed=3510000 + args.seed, repeat=args.repeat, n_envs=args.n_envs)
        candidates.append(dict(name=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               validation=ev, score=score(ev)))
    chosen = max(candidates, key=lambda c: c['score'])
    selected = MilestonePPO.load(folder / f"{chosen['name']}.zip", device=args.device)
    selected.save(folder / 'selected')
    final = evaluate(selected, episodes=args.test_count, seed=910000 + args.seed,
                     repeat=args.repeat, n_envs=args.n_envs)
    # 시작 상태와 물리가 정해져 있어 greedy는 매 판 같다. 한 판만 본다.
    greedy = evaluate(selected, episodes=1, seed=1910000 + args.seed, repeat=args.repeat,
                      n_envs=1, greedy=True)
    write(folder / 'summary.json', dict(
        selected=chosen['name'], candidates=candidates, final_test=final, greedy_diagnostic=greedy,
        decisions=monitor.model.num_timesteps, physics_ticks=monitor.ticks,
        simulated_hours=monitor.ticks / 120 / 3600, episodes=monitor.episodes,
        training_successes=monitor.wins, elapsed_seconds=time.perf_counter() - monitor.started,
        final_test_used_for_selection=False, sources_after=sources()))
    print(json.dumps(dict(FINAL=True, selected=chosen['name'],
                          selection_success=chosen['validation']['success_rate'],
                          test_success=final['success_rate'], test_cross=final['crossing_rate'],
                          greedy_success=greedy['success_rate'], failures=final['failures']),
                     ensure_ascii=False), flush=True)


def run_evaluate(args):
    ev = evaluate(MilestonePPO.load(args.model, device=args.device), episodes=args.episodes,
                  seed=args.eval_seed, repeat=args.repeat, n_envs=args.n_envs, greedy=args.greedy)
    if args.output:
        write(args.output, ev)
    print(json.dumps({k: v for k, v in ev.items() if k != 'failure_positions'}, ensure_ascii=False, indent=1))


def cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def common(c):
        c.add_argument('--repeat', type=int, default=12, help='행동 하나를 유지할 물리 틱 수 (12=0.1초)')
        c.add_argument('--n-envs', type=int, default=14)
        c.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    # 기본값은 4번 맵 최종 실험(results/seed_0~2)과 같다.
    t = sub.add_parser('train')
    common(t)
    t.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--tick-budget', type=int, default=24_000_000)
    t.add_argument('--eval-every', type=int, default=1_000_000)
    t.add_argument('--eval-count', type=int, default=20)
    t.add_argument('--test-count', type=int, default=100)
    for name, value in (('gamma', 1.), ('lr', 3e-4), ('lr-final', 3e-5), ('gae-lambda', .98),
                        ('clip-range', .2), ('target-kl', .03), ('ent-start', .03), ('ent-min', .005)):
        t.add_argument(f'--{name}', type=float, default=value)
    for name, value in (('n-steps', 256), ('batch-size', 512), ('n-epochs', 5), ('torch-threads', 1)):
        t.add_argument(f'--{name}', type=int, default=value)
    t.set_defaults(func=run_train)

    e = sub.add_parser('evaluate')
    common(e)
    e.add_argument('--model', type=Path, required=True)
    e.add_argument('--episodes', type=int, default=100)
    e.add_argument('--eval-seed', type=int, default=120000)
    e.add_argument('--greedy', action='store_true')
    e.add_argument('--output', type=Path)
    e.set_defaults(func=run_evaluate)

    args = p.parse_args()
    args.func(args)
