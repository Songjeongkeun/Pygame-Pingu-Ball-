"""Compare real PPO collection and optimization on available local devices."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time


def benchmark(timesteps=2048):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from .algorithm import BudgetedPPO
    from .config import TrainConfig
    from .env import JumpBlockEnv
    from .features import LocalGeometryExtractor
    config = TrainConfig(seed=43)
    torch.set_num_threads(1)
    devices = ['cpu']
    if torch.backends.mps.is_available():
        devices.append('mps')
    if torch.cuda.is_available():
        devices.append('cuda')
    output = dict(platform=platform.platform(), torch=str(torch.__version__),
                  cpu_threads=1, pacing_for_benchmark=False,
                  mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available(),
                  cuda_available=torch.cuda.is_available(), timesteps=timesteps,
                  training=asdict(config), results={})
    print(f'사용 가능 장치: {devices} · 장치별 {timesteps:,}행동 · 속도 비교용 가중치는 실제 학습에 사용하지 않습니다.', flush=True)
    for device in devices:
        times = []
        try:
            for _ in range(2):
                vec = DummyVecEnv([lambda: JumpBlockEnv(frame_skip=config.frame_skip)
                                   for _ in range(config.n_envs)])
                try:
                    model = BudgetedPPO('MlpPolicy', vec, device=device, seed=config.seed,
                        learning_rate=config.learning_rate, n_steps=config.n_steps,
                        batch_size=config.batch_size, n_epochs=config.n_epochs,
                        gamma=config.gamma, gae_lambda=config.gae_lambda,
                        ent_coef=config.ent_coef, clip_range=config.clip_range,
                        max_grad_norm=config.max_grad_norm, target_kl=config.target_kl,
                        policy_kwargs={'features_extractor_class': LocalGeometryExtractor,
                            'share_features_extractor': False,
                            'net_arch': dict(pi=[128, 128], vf=[128, 128])})
                    def sync():
                        if device == 'mps': torch.mps.synchronize()
                        elif device == 'cuda': torch.cuda.synchronize()
                    sync()
                    started = time.perf_counter()
                    model.learn(timesteps)
                    sync()
                    times.append(time.perf_counter()-started)
                    del model
                finally:
                    vec.close()
            seconds = sum(times)/len(times)
            output['results'][device] = dict(seconds=seconds, repeats=times,
                                              actions_per_second=timesteps/seconds)
            print(f'{device}: 평균 {seconds:.3f}초 · {timesteps/seconds:.1f}행동/초', flush=True)
        except Exception as error:
            output['results'][device] = dict(error=str(error))
            print(f'{device}: 실행 불가 ({error})', flush=True)
    successful = {name:r for name,r in output['results'].items() if 'seconds' in r}
    output['fastest_device'] = min(successful, key=lambda name: successful[name]['seconds'])
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='현재 PPO 구조의 CPU·GPU 실제 속도 비교')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'속도 비교 결과: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
