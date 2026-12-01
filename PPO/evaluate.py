"""Evaluate a frozen tutorial 2 policy without training or opening a window."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'PPO'


def main(argv=None):
    parser = argparse.ArgumentParser(description='최고 모델 고정 · 원래 튜토리얼 2 독립 평가')
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=100, help='확률적 행동 평가 횟수')
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--cpu-duty-cycle', type=float, default=0.5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--parameters', type=Path,
                        help='원본 모델과 일치하는 .pt를 직접 불러와 평가')
    parser.add_argument('--render', action='store_true', help='평가 중 실제 게임 창과 누적 통계 표시')
    parser.add_argument('--speed', type=float, default=1., help='렌더링 배속 (기본 1배)')
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error('episodes must be positive')
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('speed must be finite and positive')

    import torch
    from stable_baselines3 import PPO
    from .artifacts import model_config, require_current_schema
    from .config import RewardConfig, ShapingConfig
    from .env import JumpBlockEnv
    from .runtime import DutyCycleLimiter
    from .policy_stats import action_probabilities

    limiter = DutyCycleLimiter(args.cpu_duty_cycle)
    source = args.model.resolve()
    config = model_config(source)
    require_current_schema(config)
    if config.get('training_map') != 'tutorial2' or config['training'].get('use_curriculum'):
        raise ValueError('원래 튜토리얼 2에서 학습한 모델만 평가할 수 있습니다')
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output or source.parent.parent/'evaluations'/stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'source_model.zip').write_bytes(payload)
    (output/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    metrics_file = source.parent/'metrics.json'
    if metrics_file.exists():
        (output/'source_metrics.json').write_bytes(metrics_file.read_bytes())
    torch.set_num_threads(1)
    model = PPO.load(io.BytesIO(payload), device='cpu')
    parameter_metadata = {}
    if args.parameters:
        parameter_path = args.parameters.resolve()
        parameter_payload = parameter_path.read_bytes()
        parameters = torch.load(io.BytesIO(parameter_payload), map_location='cpu', weights_only=True)
        original = model.policy.state_dict()
        if set(parameters) != set(original) or any(
                not torch.equal(original[key], parameters[key]) for key in original):
            raise ValueError('.pt 가중치가 선택한 원본 모델과 일치하지 않습니다')
        model.policy.load_state_dict(parameters, strict=True)
        (output/'evaluated_policy.pt').write_bytes(parameter_payload)
        parameter_metadata = dict(parameter_file=str(parameter_path),
            parameter_sha256=hashlib.sha256(parameter_payload).hexdigest(),
            parameters_loaded_from_pt=True, parameters_match_source_model=True)
    shaping = ShapingConfig(**config.get('shaping', {'enabled': False}))
    env = JumpBlockEnv(frame_skip=config['training']['frame_skip'],
                       time_limit=config['training']['time_limit'],
                       reward_config=RewardConfig(**config['rewards']), shaping_config=shaping)
    rows = []
    fields = ['trial', 'deterministic', 'seed', 'success', 'reason', 'steps',
              'simulation_seconds', 'sections', 'base_reward', 'shaping_reward', 'total_reward']
    metadata = dict(source_model=str(source), source_sha256=digest,
                    model_steps=model.num_timesteps, training=False, map='tutorial2',
                    stochastic_episodes=args.episodes, seed=args.seed,
                    cpu_duty_cycle=args.cpu_duty_cycle, shaping=asdict(shaping),
                    rendered=args.render, render_speed=args.speed if args.render else None,
                    **parameter_metadata)
    print(f'학습 없이 모델 고정 · {model.num_timesteps:,}행동 시점\n저장 위치: {output}', flush=True)
    viewer = None
    stats = dict(evaluation_mode=True, steps=model.num_timesteps,
                 evaluation_total=args.episodes, episodes=0, successes=0, failures=0,
                 deterministic_result='평가 전', success_rate=0., mean_base_reward=0.,
                 mean_shaping_reward=0., phase='평가 준비', last_reason='-')
    try:
        if args.render:
            from .visualization import TrainingViewer
            viewer = TrainingViewer()
            viewer.pg.display.set_caption(f'Pingu Ball · 최고 모델 {model.num_timesteps:,} · {args.episodes}회 평가')
            print(f'게임 창 렌더링 · {args.speed:g}배속 · SPACE 일시 정지 / ESC 종료', flush=True)
        with (output/'episodes.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            # One argmax trial is separate: repeating it on this fixed map
            # would repeat the same trajectory, not add independent evidence.
            with torch.random.fork_rng(devices=[]):
                for trial in range(args.episodes+1):
                    deterministic = trial == 0
                    seed = args.seed+trial
                    torch.manual_seed(seed)
                    obs, _ = env.reset(seed=seed)
                    stats['phase'] = '최대 확률 행동' if deterministic else f'평가 {trial}/{args.episodes}'
                    while True:
                        started = time.monotonic()
                        if viewer is not None:
                            if not viewer.poll():
                                raise KeyboardInterrupt('평가 창이 닫혔습니다')
                            while viewer.paused and viewer.running:
                                viewer.poll()
                                viewer.draw(env, stats, force=True)
                                time.sleep(.03)
                            if not viewer.running:
                                raise KeyboardInterrupt('평가 창이 닫혔습니다')
                            started = time.monotonic()
                            stats['action_probabilities'] = action_probabilities(model, obs)
                        action, _ = model.predict(obs, deterministic=deterministic)
                        stats['selected_action'] = int(action)
                        obs, _, terminated, truncated, info = env.step(action)
                        if viewer is not None:
                            viewer.draw(env, stats)
                            if trial == 1 and env.episode_steps == 10:
                                viewer.draw(env, stats, force=True)
                                viewer.pg.image.save(viewer.canvas, str(output/'render_preview.png'))
                        limiter.pace()
                        if viewer is not None:
                            time.sleep(max(0., env.frame_skip/120/args.speed-(time.monotonic()-started)))
                        if terminated or truncated:
                            break
                    row = dict(trial=trial, deterministic=deterministic, seed=seed,
                               success=int(info['is_success']), reason=info['reason'],
                               steps=env.episode_steps, simulation_seconds=info['simulation_time'],
                               sections=info['sections_completed'], base_reward=info['base_return'],
                               shaping_reward=info['shaping_return'], total_reward=info['episode_return'])
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()
                    if deterministic:
                        stats['deterministic_result'] = '성공' if info['is_success'] else '실패'
                        print(f'최대 확률 행동 평가: {info["reason"]}', flush=True)
                    else:
                        wins = sum(r['success'] for r in rows[1:])
                        stats.update(episodes=trial, successes=wins, failures=trial-wins,
                            success_rate=wins/trial, last_reason=info['reason'],
                            mean_base_reward=sum(r['base_reward'] for r in rows[1:])/trial,
                            mean_shaping_reward=sum(r['shaping_reward'] for r in rows[1:])/trial)
                        if viewer is not None:
                            viewer.record_episode(trial, info['episode_return'], info['is_success'],
                                base_reward=info['base_return'], shaping_reward=info['shaping_return'])
                        if trial % 10 == 0 or trial == args.episodes:
                            print(f'확률적 행동 평가 {trial}/{args.episodes}: {wins}/{trial} 성공 ({wins/trial:.1%})', flush=True)
                    if viewer is not None:
                        viewer.draw(env, stats, force=True)
        stochastic = rows[1:]
        wins = sum(r['success'] for r in stochastic)
        rate = wins/args.episodes
        z, n = 1.959963984540054, args.episodes
        center = (rate+z*z/(2*n))/(1+z*z/n)
        margin = z*((rate*(1-rate)/n+z*z/(4*n*n))**0.5)/(1+z*z/n)
        summary = dict(**metadata, status='completed', successes=wins, success_rate=rate,
                       wilson_95_interval=[center-margin, center+margin],
                       deterministic=rows[0],
                       mean_base_reward=sum(r['base_reward'] for r in stochastic)/n,
                       mean_shaping_reward=sum(r['shaping_reward'] for r in stochastic)/n,
                       mean_sections=sum(r['sections'] for r in stochastic)/n)
        (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'완료: {wins}/{n} 성공 ({rate:.1%}) · 결과 {output/"summary.json"}', flush=True)
        if viewer is not None:
            stats['phase'] = f'{args.episodes}회 평가 완료'
            viewer.draw(env, stats, force=True)
            viewer.pg.image.save(viewer.canvas, str(output/'render_final.png'))
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == '__main__':
    main()
