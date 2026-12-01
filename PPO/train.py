"""Run from the repository root: python -m PPO.train."""
import argparse
import math
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'PPO'

from .config import RewardConfig, ShapingConfig, TrainConfig


def parse_args(argv=None):
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description='튜토리얼 2 점프 블록 PPO 학습')
    for flag, default in (
        ('timesteps', defaults.total_timesteps), ('n-envs', defaults.n_envs),
        ('n-steps', defaults.n_steps), ('batch-size', defaults.batch_size),
        ('epochs', defaults.n_epochs), ('frame-skip', defaults.frame_skip),
        ('eval-freq', defaults.eval_freq), ('eval-episodes', defaults.eval_episodes),
        ('checkpoint-freq', defaults.checkpoint_freq)):
        parser.add_argument('--' + flag, type=int, default=default)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--learning-rate', type=float, default=defaults.learning_rate)
    parser.add_argument('--gamma', type=float, default=defaults.gamma, help='할인율 (기본 1.0)')
    parser.set_defaults(headless=True)
    parser.add_argument('--headless', action='store_true', help='창 없이 터미널로 학습 (기본)')
    parser.add_argument('--live-view', dest='headless', action='store_false', help='학습 중 게임 창 표시')
    parser.add_argument('--cpu-duty-cycle', type=float, default=defaults.cpu_duty_cycle,
                        help='계산 시간 비율 (0 초과 1 이하, 기본 0.5)')
    parser.add_argument('--report', action=argparse.BooleanOptionalAction, default=True,
                        help='완료 후 그래프·재생 자료와 .pt 생성 (기본: 켜짐)')
    parser.add_argument('--realtime', action='store_true', help='관찰할 환경을 실제 게임 속도로 표시')
    parser.add_argument('--render-fps', type=int, default=30)
    parser.add_argument('--resume', type=Path, help='이전 모델 zip에서 추가 학습')
    # Retain compatibility with previous commands; tutorial 2 is now always used.
    parser.add_argument('--no-curriculum', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--no-shaping', action='store_true', help='비교 실험용: 보조 보상을 끄고 공통 보상만 사용')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'runs')
    args = parser.parse_args(argv)
    for key in ('timesteps', 'n_envs', 'n_steps', 'batch_size', 'epochs', 'frame_skip',
                'eval_freq', 'eval_episodes', 'checkpoint_freq', 'render_fps'):
        if getattr(args, key) <= 0:
            parser.error(f'--{key.replace("_", "-")} must be positive')
    if args.batch_size <= 1 or args.n_steps * args.n_envs <= 1:
        parser.error('batch size and rollout size must be greater than 1')
    if args.batch_size > args.n_steps * args.n_envs or args.n_steps * args.n_envs % args.batch_size:
        parser.error('batch size must divide n_steps * n_envs')
    if args.timesteps % args.n_envs:
        parser.error('timesteps must be divisible by n_envs for an exact action-step budget')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('learning-rate must be finite and positive')
    if not math.isfinite(args.gamma) or not 0 <= args.gamma <= 1:
        parser.error('gamma must be finite and between 0 and 1')
    if not math.isfinite(args.cpu_duty_cycle) or not 0 < args.cpu_duty_cycle <= 1:
        parser.error('cpu-duty-cycle must be finite and in (0, 1]')
    if args.resume and not args.resume.is_file():
        parser.error(f'model not found: {args.resume}')
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import torch
        import stable_baselines3
        from .algorithm import BudgetedPPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from .callbacks import TrainingCallback
        from .env import JumpBlockEnv
        from .map_info import export_map
        from .observations import OBSERVATION_SCHEMA
        from .features import LocalGeometryExtractor
        from .artifacts import save_model, require_current_schema, model_config
        from .runtime import DutyCycleLimiter
    except ImportError as error:
        raise SystemExit('학습 의존성을 먼저 설치하세요: python -m pip install -r PPO/requirements.txt\n'
                         + str(error)) from error
    config = TrainConfig(learning_rate=args.learning_rate, gamma=args.gamma,
        total_timesteps=args.timesteps, n_envs=args.n_envs,
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
        frame_skip=args.frame_skip, seed=args.seed, eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes, checkpoint_freq=args.checkpoint_freq,
        cpu_duty_cycle=args.cpu_duty_cycle)
    shaping_config = ShapingConfig(enabled=not args.no_shaping)
    if args.resume:
        prior = model_config(args.resume)
        require_current_schema(prior)
        if prior['training'].get('use_curriculum', False):
            raise ValueError('이 모델은 다른 연습 맵에서 학습했습니다. 튜토리얼 2만 학습하려면 '
                             '--resume 없이 새로 시작하세요. 기존 모델은 보존됩니다.')
        if (prior['training']['frame_skip'] != config.frame_skip
                or prior['rewards'] != asdict(RewardConfig())):
            raise ValueError('resume 모델의 frame_skip, 보상 설정이 같아야 합니다')
    # A small vector policy is faster and portable on CPU, including Apple Silicon.
    torch.set_num_threads(1)
    run_name = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    run_dir = args.output.resolve() / run_name
    for folder in ('best', 'checkpoints', 'tensorboard'):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    metadata = {'training': config.to_dict(), 'rewards': asdict(RewardConfig()),
                'shaping': asdict(shaping_config),
                'algorithm': 'PPO', 'tutorial': 2, 'training_map': 'tutorial2',
                'evaluation_map': 'tutorial2', 'device': 'cpu',
                'observation_schema': OBSERVATION_SCHEMA,
                'stable_baselines3': stable_baselines3.__version__, 'torch': torch.__version__,
                'resume_from': str(args.resume.resolve()) if args.resume else None,
                'visualization': not args.headless, 'post_training_report': args.report}
    (run_dir / 'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    export_map(run_dir / 'map.json')
    vec = DummyVecEnv([lambda: JumpBlockEnv(frame_skip=config.frame_skip,
                                           time_limit=config.time_limit, shaping_config=shaping_config)
                       for _ in range(config.n_envs)])
    vec.seed(config.seed)
    viewer = None
    limiter = DutyCycleLimiter(config.cpu_duty_cycle)
    model = callback = None
    status = 'failed'
    print(f'학습·평가 맵: 원래 튜토리얼 2 점프 블록\n학습 저장 위치: {run_dir}\n'
          f'PPO learning_rate={config.learning_rate}, gamma={config.gamma}, '
          f'목표 추가 학습 스텝={config.total_timesteps:,}', flush=True)
    print('보조 보상: ' + ('높이 +0.5 / 가로 정렬 +0.5 · 구간별 각 1회'
                          if shaping_config.enabled else '사용 안 함'), flush=True)
    try:
        if not args.headless:
            from .visualization import TrainingViewer
            viewer = TrainingViewer(fps=args.render_fps)
        kwargs = dict(learning_rate=config.learning_rate, n_steps=config.n_steps,
            batch_size=config.batch_size, n_epochs=config.n_epochs, gamma=config.gamma,
            gae_lambda=config.gae_lambda, clip_range=config.clip_range,
            ent_coef=config.ent_coef, max_grad_norm=config.max_grad_norm, target_kl=config.target_kl,
            tensorboard_log=str(run_dir / 'tensorboard'), device='cpu', verbose=0,
            seed=config.seed)
        if args.resume:
            model = BudgetedPPO.load(args.resume, env=vec, **kwargs)
        else:
            model = BudgetedPPO('MlpPolicy', vec, policy_kwargs={
                'features_extractor_class': LocalGeometryExtractor,
                'share_features_extractor': False,
                'net_arch': dict(pi=[128, 128], vf=[128, 128])}, **kwargs)
        model.runtime_limiter = limiter
        save_model(model, run_dir/'initial_model')
        callback = TrainingCallback(run_dir, config, viewer=viewer, realtime=args.realtime,
                                    shaping_config=shaping_config, limiter=limiter)
        model.learn(total_timesteps=config.total_timesteps, callback=callback,
                    reset_num_timesteps=not bool(args.resume), tb_log_name='PPO')
        status = 'completed' if viewer is None or viewer.running else 'stopped'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('\n학습을 중단하고 현재 모델을 저장합니다.', flush=True)
    finally:
        if model is not None:
            save_model(model, run_dir / 'final_model')
        if callback is not None:
            callback.close()
        elif viewer is not None:
            viewer.close()
        vec.close()
        (run_dir / 'status.json').write_text(json.dumps({
            'status': status, 'steps': model.num_timesteps if model else 0,
            'best_model': 'best/best_model.zip' if (run_dir / 'best/best_model.zip').is_file() else None,
            'final_model': 'final_model.zip' if model else None,
        }, indent=2), encoding='utf-8')
    print(f'저장 완료: {run_dir}', flush=True)
    if status == 'completed' and args.report:
        print('학습 완료. 이제 그래프와 실제 모델 재생 자료를 생성합니다.', flush=True)
        from .report import create_report
        report = create_report(run_dir, limiter=limiter)
        print(f'완료 후 시각화 자료: {report}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
