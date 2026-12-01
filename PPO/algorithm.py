"""PPO with a shorter final rollout to honor an exact action-step budget."""
from stable_baselines3 import PPO


class BudgetedPPO(PPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['runtime_limiter']

    def train(self):
        super().train()
        limiter = getattr(self, 'runtime_limiter', None)
        if limiter is not None:
            limiter.pace(force=True)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        remaining = self._total_timesteps - self.num_timesteps
        if remaining % env.num_envs:
            raise ValueError('total_timesteps must be divisible by the number of environments')
        count = min(n_rollout_steps, remaining // env.num_envs)
        if count <= 0:
            return False
        if rollout_buffer.buffer_size != count:
            self.rollout_buffer = self.rollout_buffer_class(
                count, self.observation_space, self.action_space,
                device=self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
                n_envs=self.n_envs, **self.rollout_buffer_kwargs)
        return super().collect_rollouts(env, callback, self.rollout_buffer, count)
