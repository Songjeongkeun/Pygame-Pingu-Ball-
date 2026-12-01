"""Gymnasium adapter: no game UI, no original score or collectible rewards."""
import math
from dataclasses import replace
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from pingu_ball.engine import World
from .config import RewardConfig, ShapingConfig, TrainConfig
from .map_info import make_training_level, sections_for
from .rewards import RewardTracker
from .observations import observe, OBSERVATION_SIZE


class JumpBlockEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}
    ACTIONS = (-1, 0, 1)

    def __init__(self, *, frame_skip=TrainConfig().frame_skip, time_limit=180.0, render_mode=None,
                 reward_config=None, shaping_config=None, curriculum=None, level=None, regular_stage=None):
        super().__init__()
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError('time_limit must be finite and positive')
        if render_mode not in (None, 'human', 'rgb_array'):
            raise ValueError('unsupported render_mode')
        self.frame_skip, self.time_limit = frame_skip, float(time_limit)
        self.render_mode = render_mode
        if level is not None and regular_stage is not None:
            raise ValueError('choose level or regular_stage')
        self.curriculum = curriculum
        self.regular_stage = regular_stage
        if regular_stage is not None:
            from pingu_ball.levels import make_level
            from pingu_ball.playfield import expand_playfield
            level = expand_playfield(make_level(regular_stage))
        self.level = level if level is not None else make_training_level()
        self._fixed_level = self.level
        self.task_id = ('tutorial2' if level is None else 'custom') if regular_stage is None else f'regular:{regular_stage}'
        self.task_difficulty = 3
        requested_shaping = shaping_config or ShapingConfig()
        # Only the unchanged tutorial 2 receives these training hints.
        self.shaping_config = replace(requested_shaping,
            enabled=requested_shaping.enabled and self.task_id == 'tutorial2')
        self.world = World(self.level, auto_reset=False)
        self.sections = sections_for(self.level, self.world.platforms)
        self.reward_config = reward_config or RewardConfig()
        self.rewards = RewardTracker(self.sections, self.reward_config, self.shaping_config)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-16., 16., shape=(OBSERVATION_SIZE,), dtype=np.float32)
        self.previous_action = 0
        self.episode_return = 0.0
        self.base_return = self.shaping_return = 0.0
        self.step_base_reward = self.step_shaping_reward = 0.0
        self.reward_events = []
        self.episode_steps = 0
        self.done = False
        self.viewer = None

    def _observation(self):
        return observe(self.world, self.previous_action, self.time_limit, self.rewards)

    def _info(self, reason='', awarded=()):
        return {'is_success': reason == 'success', 'reason': reason,
                'task_id': self.task_id, 'task_difficulty': self.task_difficulty,
                'curriculum_stage': self.curriculum.stage if self.curriculum else None,
                'is_original_tutorial': self.task_id == 'tutorial2',
                'sections_total': len(self.sections),
                'sections_completed': len(self.rewards.completed),
                'completed_sections': sorted(self.rewards.completed),
                'awarded_sections': list(awarded), 'armed_section': self.rewards.armed,
                'simulation_time': self.world.time, 'episode_return': self.episode_return,
                'base_return': self.base_return, 'shaping_return': self.shaping_return,
                'step_base_reward': self.step_base_reward,
                'step_shaping_reward': self.step_shaping_reward,
                'reward_events': list(self.reward_events),
                'height_milestones': sorted(self.rewards.height_completed),
                'alignment_milestones': sorted(self.rewards.alignment_completed),
                'time_remaining': max(0.0, self.time_limit - self.world.time)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.curriculum is not None:
            from .curriculum import sample_task
            self.level, self.task_id, self.task_difficulty = sample_task(self.curriculum, self.np_random)
        else:
            self.level = self._fixed_level
        self.world = World(self.level, auto_reset=False)
        self.sections = sections_for(self.level, self.world.platforms)
        active_shaping = replace(self.shaping_config,
            enabled=self.shaping_config.enabled and self.task_id == 'tutorial2')
        self.rewards = RewardTracker(self.sections, self.reward_config, active_shaping)
        self.previous_action = 0
        self.episode_return = 0.0
        self.base_return = self.shaping_return = 0.0
        self.step_base_reward = self.step_shaping_reward = 0.0
        self.reward_events = []
        self.episode_steps = 0
        self.done = False
        return self._observation(), self._info()

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset() after an episode ends')
        if not self.action_space.contains(action):
            raise ValueError('action must be 0 (left), 1 (release), or 2 (right)')
        self.previous_action = self.ACTIONS[int(action)]
        reward, awarded = 0.0, []
        self.step_base_reward = self.step_shaping_reward = 0.0
        self.reward_events = []
        terminated = truncated = timeout = False
        for _ in range(self.frame_skip):
            previous_position = (self.world.ball.x, self.world.ball.y)
            previous_time = self.world.time
            remaining = self.time_limit - self.world.time
            if remaining > 1e-10:
                self.world.step(self.previous_action, min(self.world.physics.dt, remaining))
                events = self.world.events
            else:
                events = []
            terminated = self.world.failed or self.world.cleared
            # The engine sums sub-frame CCD intervals; tolerate accumulated
            # floating-point roundoff at the exact simulation-time deadline.
            timeout = not terminated and self.world.time >= self.time_limit - 1e-8
            if timeout:
                self.world.time = self.time_limit
            bonus, milestones = self.rewards.shape(self.world, previous_position,
                                                   previous_time, timeout=timeout)
            self.reward_events.extend(milestones)
            delta, sections = self.rewards.consume(events, success=self.world.cleared,
                failure=self.world.failed, timeout=timeout)
            for section in sections:
                self.reward_events.append({'section': section, 'kind': 'section',
                    'amount': self.reward_config.section, 'simulation_time': self.world.time})
            terminal_reward = delta-len(sections)*self.reward_config.section
            if terminal_reward:
                kind = ('failure' if self.world.failed else 'success' if self.world.cleared else 'time_limit')
                self.reward_events.append({'section': '', 'kind': kind,
                    'amount': terminal_reward, 'simulation_time': self.world.time})
            # The deadline is part of this finite-horizon task, and remaining
            # time is observed. It is a true terminal state: PPO must not add
            # the critic's imagined post-deadline value to the -25 penalty.
            terminated = terminated or timeout
            reward += delta+bonus
            self.step_base_reward += delta
            self.step_shaping_reward += bonus
            awarded.extend(sections)
            if terminated or truncated:
                break
        self.episode_return += reward
        self.base_return += self.step_base_reward
        self.shaping_return += self.step_shaping_reward
        self.episode_steps += 1
        self.done = terminated or truncated
        reason = ('failure' if self.world.failed else 'success' if self.world.cleared
                  else 'time_limit' if timeout else '')
        info = self._info(reason, awarded)
        if self.world.failed:
            info['failure_detail'] = self.world.last_failure
        if self.done:
            info['episode'] = {'r': self.episode_return, 'l': self.episode_steps,
                               't': self.world.time}
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode is None:
            return None
        if self.viewer is None:
            from .visualization import TrainingViewer
            self.viewer = TrainingViewer(headless=self.render_mode == 'rgb_array')
        self.viewer.draw(self, {}, force=True)
        if self.render_mode == 'rgb_array':
            import pygame
            return pygame.surfarray.array3d(self.viewer.canvas).transpose(1, 0, 2).copy()
        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
