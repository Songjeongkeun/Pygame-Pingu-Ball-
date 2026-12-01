"""Read policy probabilities without sampling actions or changing the policy."""
import torch
import math
import numpy as np


def action_probabilities(model, observation):
    if isinstance(observation, torch.Tensor):
        tensor = observation.to(model.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
    else:
        tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        distribution = model.policy.get_distribution(tensor)
        return distribution.distribution.probs[0].detach().cpu().numpy().copy()


def policy_diagnostics(model, observations):
    """Measure actual policy saturation without drawing random samples."""
    observations = np.asarray(observations)
    observations = observations.reshape((-1,) + model.observation_space.shape)
    indices = np.linspace(0, len(observations) - 1, min(512, len(observations)), dtype=int)
    tensor, _ = model.policy.obs_to_tensor(observations[indices])
    with torch.no_grad():
        distribution = model.policy.get_distribution(tensor).distribution
        probs = distribution.probs
        normalized_entropy = distribution.entropy().mean() / math.log(probs.shape[-1])
        mean_probs = probs.mean(dim=0).cpu().numpy()
        return {'normalized_entropy': float(normalized_entropy.cpu()),
                'mean_max_probability': float(probs.max(dim=-1).values.mean().cpu()),
                'left_probability': float(mean_probs[0]),
                'release_probability': float(mean_probs[1]),
                'right_probability': float(mean_probs[2])}


def parameter_diagnostics(model):
    """Summarize actual learned weights; never print thousands of tensors."""
    with torch.no_grad():
        parameters = [p.detach().reshape(-1).cpu() for p in model.policy.parameters() if p.requires_grad]
        values = torch.cat(parameters)
        bias = model.policy.action_net.bias.detach().cpu().tolist()
        return dict(parameter_count=values.numel(), parameter_tensors=len(parameters),
            weight_mean=float(values.mean()), weight_std=float(values.std(correction=0)),
            weight_min=float(values.min()), weight_max=float(values.max()),
            weight_l2=float(values.norm()), actor_bias_left=bias[0],
            actor_bias_release=bias[1], actor_bias_right=bias[2])
