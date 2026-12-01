"""Replay a saved PPO policy: python -m PPO.play [model.zip]."""
import argparse
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'PPO'


def main(argv=None):
    parser = argparse.ArgumentParser(description='저장된 PPO 모델 재생 / 평가')
    parser.add_argument('model', nargs='?', type=Path, help='생략하면 가장 최근 실행의 최고 모델')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--stochastic', action='store_true', help='정책 확률에 따라 행동 샘플링')
    parser.add_argument('--speed', type=float, default=1.0, help='화면 재생 배속')
    parser.add_argument('--stage', type=int, choices=range(1, 13), help='일반 스테이지에서 별도 테스트')
    args = parser.parse_args(argv)
    if args.episodes <= 0 or not 0 < args.speed < float('inf'):
        parser.error('episodes and speed must be positive and finite')
    if args.model is None:
        from .artifacts import model_config, require_current_schema
        models = []
        for candidate in (Path(__file__).resolve().parent / 'runs').glob('*/best/best_model.zip'):
            try:
                candidate_config = model_config(candidate)
                require_current_schema(candidate_config)
                if candidate_config['training'].get('use_curriculum', False):
                    continue
                models.append(candidate)
            except ValueError:
                continue
        if not models:
            parser.error('새 공통 입력 구조의 최고 모델이 없습니다. 먼저 python -m PPO.train을 실행하세요')
        args.model = max(models, key=lambda p: p.stat().st_mtime)
    if not args.model.is_file():
        parser.error(f'model not found: {args.model}')
    from stable_baselines3 import PPO
    import torch
    from .artifacts import model_config, require_current_schema
    from .config import RewardConfig, ShapingConfig
    from .env import JumpBlockEnv
    from .policy_stats import action_probabilities
    torch.set_num_threads(1)
    config = model_config(args.model)
    try:
        require_current_schema(config)
    except ValueError as error:
        parser.error(str(error))
    env = JumpBlockEnv(frame_skip=config['training']['frame_skip'],
        time_limit=config['training']['time_limit'], regular_stage=args.stage,
        reward_config=RewardConfig(**config['rewards']),
        shaping_config=ShapingConfig(**config.get('shaping', {'enabled': False})))
    model = PPO.load(args.model, device='cpu')
    viewer = None
    results = []
    stats = {'phase': '저장 모델 재생', 'steps': model.num_timesteps,
             'total_timesteps': config['training']['total_timesteps'],
             'learning_rate': config['training']['learning_rate'],
             'gamma': config['training']['gamma']}
    print(f'재생 모델: {args.model.resolve()}', flush=True)
    try:
        if not args.headless:
            from .visualization import TrainingViewer
            viewer = TrainingViewer()
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=config['training']['seed'] + episode)
            done = False
            while not done:
                started = time.monotonic()
                if viewer is not None:
                    if not viewer.poll():
                        return 0
                    while viewer.paused and viewer.running:
                        viewer.poll()
                        viewer.draw(env, {**stats, 'phase': '재생 일시 정지'}, force=True)
                        time.sleep(1 / 30)
                    if not viewer.running:
                        return 0
                draw_frame = viewer is not None and viewer.ready()
                if draw_frame:
                    stats['action_probabilities'] = action_probabilities(model, obs)
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                stats['selected_action'] = int(action)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                if viewer is not None:
                    stats.update(phase='저장 모델 재생', episodes=episode,
                                 last_reason=info['reason'] or '-')
                    if draw_frame:
                        viewer.draw(env, stats, force=True)
                    time.sleep(max(0.0, env.frame_skip / 120 / args.speed - (time.monotonic() - started)))
            results.append(info)
            if viewer is not None:
                viewer.record_episode(episode + 1, info['episode_return'], info['is_success'],
                    base_reward=info['base_return'], shaping_reward=info['shaping_return'])
                latest = viewer.history[-1]
                stats.update(phase=info['reason'], episodes=episode + 1, last_reason=info['reason'],
                             mean_reward=latest['mean_reward'],
                             mean_base_reward=latest['mean_base_reward'],
                             mean_shaping_reward=latest['mean_shaping_reward'],
                             success_rate=latest['success_rate'])
                viewer.draw(env, stats, force=True)
            print(f'에피소드 {episode + 1}: {info["reason"]}, '
                  f'공통 {info["base_return"]:+.1f} / 보조 {info["shaping_return"]:+.1f}, 핵심 구간 '
                  f'{info["sections_completed"]}/{info["sections_total"]}, '
                  f'{info["simulation_time"]:.2f}초', flush=True)
        print(f'성공률: {sum(r["is_success"] for r in results) / len(results):.1%}', flush=True)
    finally:
        env.close()
        if viewer is not None:
            viewer.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
