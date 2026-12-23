"""튜토리얼 4(상하 이동 리프트)를 팀 공통 규격으로 학습하는 환경.

팀 `MilestoneEnv`의 게임 물리, 관측(OBS_SIZE), 행동 3개(왼쪽·무입력·오른쪽)를 그대로 쓴다.
바꾸는 것은 학습기에 주는 보상뿐이다.

보상 (원점수, 학습기에는 /100):
    팀 공통   이글루 도착 +100, 실패·180초 제한 -25, 리프트→도착 발판 최초 착지 +10
    4번 전용  리프트 최초 착지 +10 (한 판에 한 번)
              리프트가 높은 위치(윗면 y <= high_y)일 때 리프트에 착지 +10 (한 판에 한 번)
    선택      포텐셜 기반 접근 보상 (기본 0, 꺼짐)

리프트 높이 기준 334px은 리프트에서 반동한 공이 도착 발판(윗면 y=256)보다 위로
올라가 64px 틈을 건널 수 있는 대략의 한계다. 기존 tutorial_2_4 4번 실험과 같은 값이다.
그 실험의 "오른쪽으로 1px마다 +0.045" 보상은 기본으로 쓰지 않는다. 팀 기본 모델이
오른쪽만 눌러 리프트 앞 틈에 빠졌기 때문이다. 필요하면 approach 계수를 주어
포텐셜 기반(되돌아가면 깎이고, 종료 시 합계가 상수)으로만 켠다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from rl.milestone_env import OBS_SIZE, MilestoneEnv


START_TYPES = ('original', 'edge', 'lift', 'finish')


@dataclass(frozen=True)
class StartMix:
    """학습용 시작 위치 비율 (커리큘럼). 평가는 항상 원래 시작점만 쓴다.

    original  원래 시작점 (시작 발판 왼쪽, 반동 최고점)
    edge      시작 발판 오른쪽 끝 위 (리프트 앞 64px 틈 바로 왼쪽)
    lift      리프트 바로 위 (반동 최고점 높이)
    finish    도착 발판 왼쪽 끝 위. 리프트→도착 발판 구간은 이미 달성한 것으로 둔다(+10 없음).
              9차 시도 시드 2는 도착 발판에서 이글루로 가는 법을 잊은 뒤, 착지하고 일부러
              떨어지는 쪽으로 굳었다(떨어지기와 60초 중단이 같은 -25점이라 손해가 없다).

    원래 시작점은 시작 발판 왼쪽 끝에서 32px밖에 떨어져 있지 않아, 무작위 탐색으로는
    거의 왼쪽으로 떨어진다. 첫 학습(400만 틱)에서 2,618판 중 리프트 착지가 1번이었다.
    """

    original: float = 1.
    edge: float = 0.
    lift: float = 0.
    finish: float = 0.

    def probabilities(self):
        values = [self.original, self.edge, self.lift, self.finish]
        if min(values) < 0 or sum(values) <= 0:
            raise ValueError('시작 위치 비율이 잘못되었습니다')
        return [v / sum(values) for v in values]


@dataclass(frozen=True)
class Stage4Bonus:
    """4번 전용 중간 보상 설정."""

    lift_first: float = 10.  # 리프트 최초 착지
    lift_high: float = 10.  # 리프트 윗면이 high_y 이하일 때 착지
    high_y: float = 334.  # 이 높이 이상으로 올라간 리프트에서는 도착 발판에 닿을 수 있다
    approach: float = 0.  # 포텐셜 기반 접근 보상 계수 (점/px). 0이면 사용하지 않는다
    # 틈 건너기 보상 (최대 점수). 마지막 착지가 리프트이고 공 아랫면이 도착 발판 윗면보다
    # 높을 때, 리프트 오른쪽 끝→도착 발판 왼쪽 끝 사이를 처음 나아간 비율만큼 준다.
    # 리프트가 낮을 때 뛰어든 시도(공이 발판보다 낮음)에는 주지 않는다. 0이면 사용하지 않는다.
    gap: float = 0.
    # 도착 발판 위 이글루 접근 포텐셜 계수 (점/px). 리프트→도착 발판 구간을 달성한 뒤에만
    # 도착 발판 왼쪽 끝에서 이글루 왼쪽 끝까지 가로 거리로 계산한다(최대 약 448px).
    # 3·4차 시도에서 도착 발판 위에서 제자리 반동만 하다 180초 제한에 걸리는 판이 생겼다.
    # 포텐셜 기반이므로 한 판의 합계는 0이고, 최적 정책을 바꾸지 않는다. 0이면 사용하지 않는다.
    goal_approach: float = 0.
    # 도착 발판 위 시간 감점 (점/행동, 행동 1번 = 0.1초). 리프트→도착 발판 구간을 달성한 뒤에만 준다.
    # γ=1에서는 5초 만에 도착하든 90초 만에 도착하든 +100으로 같아서, 6차 시도 정책은 도착 발판
    # 위에서 좌우로 오가다 180초 제한에 걸렸다. 포텐셜 보상은 제자리 왕복에 아무 비용이 없어
    # 이를 막지 못한다. 0이면 사용하지 않는다.
    finish_time_cost: float = 0.


class Stage4CommonEnv(gym.Env):
    """팀 MilestoneEnv(stage=4)를 감싸고 학습 보상에만 4번 전용 보상을 더한다."""

    metadata = {'render_modes': []}

    def __init__(self, repeat: int = 12, limit: float = 180., bonus: Stage4Bonus | None = None,
                 starts: StartMix | None = None, seed: int | None = None, cutoff: float = 0.):
        """cutoff: 학습 전용 중단 시간(초). 0이면 끄고, 평가는 항상 끈다.

        γ=1에서는 180초 제한의 -25점이 너무 늦게 와서, 7차 시도 정책은 시작 발판에서 180초 동안
        기다리기만 하는 판이 많았다. 학습 판은 cutoff 초에 끊고 시간 초과와 같은 -25점을 준다.
        팀 환경의 제한 시간(관측의 남은 시간 비율)은 180초 그대로 두어 학습·평가 관측이 같다.
        """
        super().__init__()
        self.cutoff = float(cutoff)
        self.bonus = bonus or Stage4Bonus()
        self.starts = starts or StartMix()
        self.start_rng = np.random.default_rng(seed)
        self.repeat = int(repeat)
        self.team = MilestoneEnv(stage=4, limit=limit, repeat=self.repeat)
        self.raw = self.team.unwrapped
        self.observation_space = self.team.observation_space
        self.action_space = self.team.action_space
        if self.action_space.n != 3 or self.observation_space.shape != (OBS_SIZE,):
            raise AssertionError('팀 공통 관측 또는 행동 규격이 바뀌었습니다')
        self.reset()

    # ----- 보상 계산 -------------------------------------------------------------
    def _finish_left(self):
        return min(self.raw.platform_by_id[i].x for i in self.raw.platform_by_id
                   if str(i).startswith('finish-'))

    def potential(self):
        """포텐셜 합. approach: 도착 발판 왼쪽 끝까지의 가로 진행. goal_approach: 도착 발판에
        올라간 뒤(구간 달성은 되돌릴 수 없는 상태) 이글루까지의 가로 진행. 둘 다 0이면 0."""
        value = 0.
        x = float(self.raw.world.ball.x)
        if self.bonus.approach:
            value += self.bonus.approach * (min(x, self.finish_left) - self.spawn_x)
        if self.bonus.goal_approach and self.raw.tracker.completed:
            value += self.bonus.goal_approach * (min(x, self.goal_left) - self.finish_left)
        return value

    def _on_tick(self, world, tick, direction):
        """원래 물리의 실제 착지 이벤트만 읽는다. 물리 상태는 바꾸지 않는다."""
        if world.failed:
            return
        for kind, platform_id in world.events:
            if kind == 'land':
                self.last_land = platform_id
            if kind != 'land' or platform_id != 'lift':
                continue
            self.lift_contacts += 1
            if not self.lift_first:
                self.lift_first = True
                self._step_bonus += self.bonus.lift_first
                self.events.append(dict(kind='lift_first', points=self.bonus.lift_first, tick=tick))
            top = world.special.platforms['lift'].rect_at(world.time, world.physics)[1]
            if not self.lift_high and top <= self.bonus.high_y:
                self.lift_high = True
                self._step_bonus += self.bonus.lift_high
                self.events.append(dict(kind='lift_high', points=self.bonus.lift_high,
                                        tick=tick, lift_top=float(top)))
        if self.bonus.gap and self.last_land == 'lift' and self.gap_best < 1.:
            ball = world.ball
            if ball.y + world.physics.radius <= self.finish_top:
                lx, _, lw, _ = world.special.platforms['lift'].rect_at(world.time, world.physics)
                span = self.finish_left - (lx + lw)
                progress = min(1., max(0., (ball.x - (lx + lw)) / span))
                if progress > self.gap_best:
                    gain = self.bonus.gap * (progress - self.gap_best)
                    self.gap_best = progress
                    self._step_bonus += gain
                    self.gap_return += gain

    def _move_ball(self, start):
        """커리큘럼 시작점으로 공을 옮긴다. 공은 정지 상태로 발판 위 반동 최고점에 둔다."""
        world = self.raw.world
        physics = world.physics
        if start == 'edge':
            right = max(p.x + p.w for i, p in self.raw.platform_by_id.items()
                        if str(i).startswith('start-'))
            top = min(p.y for i, p in self.raw.platform_by_id.items() if str(i).startswith('start-'))
            x = right - 24.
        elif start == 'lift':
            lx, top, lw, _ = world.special.platforms['lift'].rect_at(world.time, physics)
            x = lx + lw / 2
        elif start == 'finish':
            top = self.finish_top
            x = self.finish_left + 32.
            # 실제 판에서 도착 발판 위 상태와 관측이 같도록 구간 달성 표시를 켠다. 보상은 주지 않는다.
            self.raw.tracker.completed.update(spec.id for spec in self.raw.specs)
        else:
            raise ValueError(start)
        world.ball.x, world.ball.y = float(x), float(top - physics.radius - physics.bounce_height)
        world.ball.vx = world.ball.vy = 0.

    # ----- Gym 인터페이스 -----------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.team.reset(seed=seed, options=options)
        self.lift_first = self.lift_high = False
        self.lift_contacts = 0
        self.events = []
        self.last_land = None
        self.gap_best = 0.
        self.gap_return = 0.
        self.finish_time_return = 0.
        self.cut = False
        self.finish_left = self._finish_left()
        self.finish_top = min(p.y for i, p in self.raw.platform_by_id.items()
                              if str(i).startswith('finish-'))
        forced = (options or {}).get('start')
        self.start = forced or START_TYPES[int(self.start_rng.choice(len(START_TYPES),
                                                                      p=self.starts.probabilities()))]
        if self.start != 'original':
            self._move_ball(self.start)
            obs = self.team.observation(self.raw.observe())
            info = self.raw.info()
            if self.start == 'lift':
                # 리프트 위에서 시작한 판은 리프트 최초 착지 보상을 주지 않는다(공짜 점수 방지).
                self.lift_first = True
        self.personal_return = 0.  # 4번 전용 보상 합계
        self.shaping_return = 0.  # 포텐셜 보상 합계
        self.spawn_x = float(self.raw.world.ball.x)
        self.finish_left = self._finish_left()
        self.goal_left = float(self.raw.level.goal[0])
        self.phi = self.potential()
        return obs, self._info(info)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f'잘못된 행동: {action}')
        self._step_bonus = 0.
        on_finish = bool(self.raw.tracker.completed)
        raw_obs, team_reward, done, truncated, info = self.raw.step(int(action), on_tick=self._on_tick)
        if self.cutoff and not done and self.raw.world.time >= self.cutoff - 1e-9:
            done = True
            self.cut = True
            self._step_bonus -= 25.
            self.events.append(dict(kind='training_cutoff', points=-25., seconds=float(self.raw.world.time)))
        if on_finish and self.bonus.finish_time_cost:
            self._step_bonus -= self.bonus.finish_time_cost
            self.finish_time_return -= self.bonus.finish_time_cost
        obs = self.team.observation(raw_obs)
        # 포텐셜 보상: 종료 상태의 포텐셜을 0으로 두어 한 판의 합계가 -phi(시작)=0으로 고정된다.
        phi_next = 0. if done else self.potential()
        shaping = phi_next - self.phi
        self.phi = phi_next
        self.personal_return += self._step_bonus
        self.shaping_return += shaping
        points = team_reward * 100. + self._step_bonus + shaping
        return obs, float(points / 100.), done, truncated, self._info(info)

    def _info(self, info):
        """팀 기록(episode_return 등)은 그대로 두고 4번 전용 기록을 덧붙인다."""
        if self.cut:
            info = dict(info, reason='training_cutoff')
        return dict(info, start=self.start, training_cutoff=self.cut,
                    lift_first=self.lift_first, lift_high=self.lift_high,
                    gap_progress=self.gap_best, gap_return=self.gap_return,
                    finish_time_return=self.finish_time_return,
                    lift_contacts=self.lift_contacts, personal_events=list(self.events),
                    personal_return=self.personal_return, approach_return=self.shaping_return,
                    shaped_return=float(info['episode_return']) + self.personal_return + self.shaping_return,
                    ball=(float(self.raw.world.ball.x), float(self.raw.world.ball.y)),
                    bonus_settings=asdict(self.bonus))

    def close(self):
        self.team.close()
