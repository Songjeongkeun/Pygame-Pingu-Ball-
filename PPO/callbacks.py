"""Live statistics, separate evaluation, and independent best/checkpoint saves."""
from collections import deque
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .env import JumpBlockEnv
from .policy_stats import action_probabilities, policy_diagnostics, parameter_diagnostics
from .artifacts import save_model
from .config import ShapingConfig


class TrainingCallback(BaseCallback):
    def __init__(self, run_dir, config, *, viewer=None, realtime=False, shaping_config=None, limiter=None):
        super().__init__()
        self.run_dir, self.config = Path(run_dir), config
        self.viewer, self.realtime = viewer, realtime
        self.shaping_config = shaping_config or ShapingConfig()
        self.limiter = limiter
        self.recent = deque(maxlen=100)
        self.episodes = 0
        self.best_rank = None
        self.best_reward = 0.0
        self.eval_success_rate = 0.0
        self.last_reason = '-'
        self.last_eval = self.last_checkpoint = 0
        self.started = time.monotonic()
        self.start_steps = 0
        self.files = []
        self.terminal_file = (self.run_dir/'terminal.log').open('w', encoding='utf-8')
        self.files.append(self.terminal_file)
        self.closed = False
        self.stats = {}
        self.health = {}
        self.collapse_warned = False
        self.episode_csv = self._csv('episodes.csv',
            ['steps', 'episode', 'reward', 'length', 'simulation_seconds', 'success', 'sections', 'reason',
             'mean_reward_100', 'success_rate_100', 'task_id', 'base_reward', 'shaping_reward',
             'mean_base_reward_100', 'mean_shaping_reward_100'])
        self.reward_csv = self._csv('reward_events.csv',
            ['steps', 'environment', 'section', 'kind', 'amount', 'simulation_time'])
        self.eval_csv = self._csv('evaluations.csv',
            ['steps', 'deterministic_success', 'success_rate', 'mean_reward', 'mean_sections',
             'mean_seconds', 'mean_success_seconds', 'is_best', 'domain',
             'mean_shaping_reward', 'mean_total_reward'])
        self.health_csv = self._csv('policy_health.csv',
            ['steps', 'normalized_entropy', 'mean_max_probability', 'left_probability',
             'release_probability', 'right_probability', 'exploration_stalled'])
        self.parameter_csv = self._csv('parameters.csv',
            ['steps', 'parameter_count', 'parameter_tensors', 'weight_mean', 'weight_std',
             'weight_min', 'weight_max', 'weight_l2', 'actor_bias_left',
             'actor_bias_release', 'actor_bias_right', 'optimizer_updates'])

    def _terminal(self, message):
        print(message, flush=True)
        self.terminal_file.write(message+'\n')
        self.terminal_file.flush()

    def _terminal_snapshot(self):
        stats = self._statistics()
        weights = parameter_diagnostics(self.model)
        row = dict(steps=self.num_timesteps, **weights, optimizer_updates=self.model._n_updates)
        self.parameter_csv.writerow(row)
        for handle in self.files:
            handle.flush()
        probs = [self.health.get(key, 0.) for key in
                 ('left_probability', 'release_probability', 'right_probability')]
        self._terminal(
            f'[{stats["run_steps"]:,}/{self.config.total_timesteps:,}] '
            f'최근100회 보상 공통 {stats["mean_base_reward"]:+.2f} / '
            f'보조 {stats["mean_shaping_reward"]:+.2f} | '
            f'성공률 {stats["success_rate"]:.1%} | 구간 {stats["mean_sections"]:.2f}/3 | '
            f'입력확률(최근 수집 평균) ← {probs[0]:.1%} · 놓기 {probs[1]:.1%} · → {probs[2]:.1%}')
        self._terminal(
            f'  학습 파라미터 {weights["parameter_count"]:,}개 | '
            f'가중치 평균 {weights["weight_mean"]:+.5f}, 표준편차 {weights["weight_std"]:.5f}, '
            f'L2 {weights["weight_l2"]:.3f} | 출력층 bias '
            f'[{weights["actor_bias_left"]:+.4f}, {weights["actor_bias_release"]:+.4f}, '
            f'{weights["actor_bias_right"]:+.4f}] | 최적화 {self.model._n_updates}회')
        (self.run_dir/'progress.json').write_text(json.dumps({
            **stats, 'policy': self.health, 'parameters': row}, ensure_ascii=False, indent=2), encoding='utf-8')

    def _csv(self, name, fields):
        handle = (self.run_dir / name).open('w', newline='', encoding='utf-8')
        self.files.append(handle)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        return writer

    def _on_training_start(self):
        self.start_steps = self.num_timesteps
        self.last_eval = self.last_checkpoint = self.num_timesteps
        self._terminal(f'PPO-Clip | 원래 튜토리얼 2 | 행동 {self.config.total_timesteps:,}회 | '
            f'lr={self.config.learning_rate} gamma={self.config.gamma} '
            f'GAE={self.config.gae_lambda} clip={self.config.clip_range} entropy={self.config.ent_coef}\n'
            f'CPU 1스레드 · 계산 비율 {self.config.cpu_duty_cycle:.0%} · '
            f'환경 {self.config.n_envs} · 수집 {self.config.n_steps} · '
            f'배치 {self.config.batch_size} · epochs {self.config.n_epochs} · seed {self.config.seed}')

    def _statistics(self):
        self.stats = {
            'steps': self.num_timesteps, 'episodes': self.episodes,
            'run_steps': self.num_timesteps - self.start_steps,
            'total_timesteps': self.config.total_timesteps,
            'learning_rate': self.config.learning_rate,
            'gamma': self.config.gamma,
            'mean_reward': float(np.mean([r['reward'] for r in self.recent])) if self.recent else 0.0,
            'mean_base_reward': float(np.mean([r['base_reward'] for r in self.recent])) if self.recent else 0.,
            'mean_shaping_reward': float(np.mean([r['shaping_reward'] for r in self.recent])) if self.recent else 0.,
            'success_rate': float(np.mean([r['success'] for r in self.recent])) if self.recent else 0.0,
            'mean_sections': float(np.mean([r['sections'] for r in self.recent])) if self.recent else 0.0,
            'eval_success_rate': self.eval_success_rate, 'best_reward': self.best_reward,
            'last_reason': self.last_reason,
            'fps': (self.num_timesteps - self.start_steps) / max(0.01, time.monotonic() - self.started),
            'phase': '학습 중',
            'exploration_stalled': self.health.get('exploration_stalled', False),
        }
        return self.stats

    def _check_policy_health(self):
        observations = self.model.rollout_buffer.observations
        health = policy_diagnostics(self.model, observations)
        no_progress = bool(self.recent) and not any(r['sections'] or r['success'] for r in self.recent)
        stalled = (self.num_timesteps - self.start_steps >= 10_000 and no_progress
                   and health['normalized_entropy'] < 0.02
                   and max(health['left_probability'], health['release_probability'],
                           health['right_probability']) > 0.995)
        self.health = dict(steps=self.num_timesteps, **health, exploration_stalled=stalled)
        self.health_csv.writerow(self.health)
        for key, value in health.items():
            self.logger.record('policy_health/' + key, value)
        if stalled and not self.collapse_warned:
            self.collapse_warned = True
            self._terminal('탐색 정체 감지: 구간 보상 없이 정책이 한 입력에 고정됐습니다.')
        (self.run_dir / 'policy_health.json').write_text(json.dumps(self.health, indent=2), encoding='utf-8')
        for handle in self.files:
            handle.flush()

    def _on_rollout_end(self):
        self._check_policy_health()
        self._terminal_snapshot()

    def _display(self, env, phase='학습 중', force=False, *, observation=None, action=None):
        if self.viewer is None:
            return True
        if not self.viewer.poll():
            return False
        self.stats['phase'] = phase
        if force or self.viewer.ready() or self.viewer.paused:
            if observation is not None:
                self.stats['action_probabilities'] = action_probabilities(self.model, observation)
                self.stats['selected_action'] = int(action) if action is not None else None
            self.viewer.draw(env, self.stats, force=True)
        while self.viewer.paused and self.viewer.running:
            time.sleep(1 / 30)
            self.viewer.poll()
            self.viewer.draw(env, self.stats, force=True)
        return self.viewer.running

    def _on_step(self):
        if self.limiter is not None:
            self.limiter.pace()
        for index, (done, info) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
            for event in info['reward_events']:
                self.reward_csv.writerow(dict(steps=self.num_timesteps, environment=index, **event))
            if not done:
                continue
            self.episodes += 1
            episode = info['episode']
            record = {'steps': self.num_timesteps, 'episode': self.episodes,
                      'reward': float(episode['r']), 'length': episode['l'],
                      'base_reward': info['base_return'], 'shaping_reward': info['shaping_return'],
                      'simulation_seconds': info['simulation_time'],
                      'success': int(info['is_success']), 'sections': info['sections_completed'],
                      'reason': info['reason'], 'task_id': info['task_id']}
            self.recent.append(record)
            record['mean_reward_100'] = float(np.mean([r['reward'] for r in self.recent]))
            record['success_rate_100'] = float(np.mean([r['success'] for r in self.recent]))
            record['mean_base_reward_100'] = float(np.mean([r['base_reward'] for r in self.recent]))
            record['mean_shaping_reward_100'] = float(np.mean([r['shaping_reward'] for r in self.recent]))
            self.episode_csv.writerow(record)
            self.last_reason = info['reason']
            if self.viewer is not None:
                self.viewer.record_episode(self.episodes, record['reward'], record['success'],
                    base_reward=record['base_reward'], shaping_reward=record['shaping_reward'])
        stats = self._statistics()
        self.logger.record('custom/success_rate_100', stats['success_rate'])
        self.logger.record('custom/sections_100', stats['mean_sections'])
        self.logger.record('custom/base_reward_100', stats['mean_base_reward'])
        self.logger.record('custom/shaping_reward_100', stats['mean_shaping_reward'])
        self.logger.record('custom/total_reward_100', stats['mean_reward'])
        if not self._display(self.training_env.envs[0].unwrapped,
                             observation=self.locals['obs_tensor'][:1],
                             action=self.locals['actions'][0]):
            return False
        if self.realtime:
            time.sleep(self.config.frame_skip / 120)
        if self.num_timesteps - self.last_checkpoint >= self.config.checkpoint_freq:
            save_model(self.model, self.run_dir / 'checkpoints' / f'ppo_{self.num_timesteps}')
            self.last_checkpoint = self.num_timesteps
        if self.num_timesteps - self.last_eval >= self.config.eval_freq:
            if not self.evaluate():
                return False
        for handle in self.files:
            handle.flush()
        return True

    def evaluate(self):
        results = []
        count = 1 + self.config.eval_episodes
        # Sampling evaluation actions must not alter the training RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed+10_000)
            for index in range(count):
                deterministic = index == 0
                env = JumpBlockEnv(frame_skip=self.config.frame_skip,
                                   time_limit=self.config.time_limit, shaping_config=self.shaping_config)
                try:
                    obs, _ = env.reset(seed=self.config.seed+10_000+index)
                    while True:
                        action_obs = obs
                        action, _ = self.model.predict(obs, deterministic=deterministic)
                        obs, _, terminated, truncated, info = env.step(action)
                        if self.limiter is not None:
                            self.limiter.pace()
                        if not self._display(env, f'튜토리얼 2 평가 {index+1}/{count}',
                                             observation=action_obs, action=action):
                            return False
                        if terminated or truncated:
                            break
                    info['evaluation_deterministic'] = deterministic
                    results.append(info)
                finally:
                    env.close()
        success_times = [r['simulation_time'] for r in results if r['is_success']]
        original = dict(steps=self.num_timesteps, domain='tutorial2',
            deterministic_success=int(results[0]['is_success']),
            success_rate=float(np.mean([r['is_success'] for r in results])),
            # Keep model selection comparable with the original task: an
            # agent cannot win the ranking by collecting auxiliary bonuses.
            mean_reward=float(np.mean([r['base_return'] for r in results])),
            mean_shaping_reward=float(np.mean([r['shaping_return'] for r in results])),
            mean_total_reward=float(np.mean([r['episode_return'] for r in results])),
            mean_sections=float(np.mean([r['sections_completed'] for r in results])),
            mean_seconds=float(np.mean([r['simulation_time'] for r in results])),
            mean_success_seconds=float(np.mean(success_times)) if success_times else self.config.time_limit,
            is_best=0)
        self.eval_success_rate = original['success_rate']
        rank = (original['deterministic_success'], original['success_rate'],
                original['mean_reward'], original['mean_sections'],
                -original['mean_success_seconds'])
        is_best = self.best_rank is None or rank > self.best_rank
        if is_best:
            self.best_rank, self.best_reward = rank, original['mean_reward']
            original['is_best'] = 1
            save_model(self.model, self.run_dir/'best'/'best_model')
            (self.run_dir/'best'/'metrics.json').write_text(json.dumps({
                'ranking': list(rank), **original, 'suites': {'tutorial2': original},
                'episodes': {'tutorial2': results}}, indent=2), encoding='utf-8')
        self.eval_csv.writerow(original)
        self.logger.record('eval/tutorial2/success_rate', original['success_rate'])
        self.logger.record('eval/tutorial2/base_reward', original['mean_reward'])
        self.logger.record('eval/tutorial2/shaping_reward', original['mean_shaping_reward'])
        self.last_eval = self.num_timesteps
        for handle in self.files:
            handle.flush()
        self._terminal(f'평가 {self.num_timesteps:,} steps: 튜토리얼 2 성공률 {self.eval_success_rate:.1%}'
              + (' · 최고 모델 저장' if is_best else ''))
        return True

    def _on_training_end(self):
        # A short run still produces an independently evaluated best model.
        # The last PPO optimizer update happens after the final on_step call.
        # Always assess those updated weights, even at an evaluation boundary.
        if self.model.rollout_buffer.full:
            self._check_policy_health()
            self._terminal_snapshot()
        if self.viewer is None or self.viewer.running:
            self.evaluate()

    def close(self):
        if self.closed:
            return
        self.closed = True
        for handle in self.files:
            handle.close()
        if self.viewer is not None:
            self.viewer.close()
