"""Shared, explicit training and reward settings."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RewardConfig:
    success: float = 100.0
    failure: float = -25.0
    timeout: float = -25.0
    section: float = 10.0


@dataclass(frozen=True)
class ShapingConfig:
    enabled: bool = True
    height: float = 0.5
    alignment: float = 0.5
    vertical_tolerance: float = 16.0

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0
               for value in (self.height, self.alignment, self.vertical_tolerance)):
            raise ValueError('보조 보상과 높이 허용 범위는 유한한 음이 아닌 값이어야 합니다')


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 0.0001
    total_timesteps: int = 200_000
    time_limit: float = 180.0
    frame_skip: int = 20
    n_envs: int = 4
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.03
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    seed: int = 42
    eval_freq: int = 20_000
    eval_episodes: int = 5
    checkpoint_freq: int = 50_000
    use_curriculum: bool = False
    cpu_duty_cycle: float = 0.5

    def to_dict(self):
        return asdict(self)
