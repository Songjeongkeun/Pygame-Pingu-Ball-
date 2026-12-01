"""Share a tile encoder across every map and pool without slot-order bias."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from .observations import (STATE_FEATURES, PLATFORM_SLOTS, PLATFORM_FEATURES,
                           HAZARD_SLOTS, HAZARD_FEATURES)


class LocalGeometryExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.state_net = nn.Sequential(nn.Linear(STATE_FEATURES, 32), nn.ReLU())
        self.tile_net = nn.Sequential(nn.Linear(PLATFORM_FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.hazard_net = nn.Sequential(nn.Linear(HAZARD_FEATURES, 32), nn.ReLU())
        self.output_net = nn.Sequential(nn.Linear(224, features_dim), nn.ReLU())

    @staticmethod
    def pool(tokens, network):
        mask = tokens[:, :, :1]
        encoded = network(tokens)
        average = (encoded*mask).sum(1)/mask.sum(1).clamp(min=1)
        maximum = encoded.masked_fill(mask == 0, -1e9).max(1).values
        maximum = torch.where(mask.sum(1) > 0, maximum, torch.zeros_like(maximum))
        return torch.cat((average, maximum), dim=1)

    def forward(self, observations):
        offset = STATE_FEATURES + PLATFORM_SLOTS*PLATFORM_FEATURES
        state = self.state_net(observations[:, :STATE_FEATURES])
        tiles = observations[:, STATE_FEATURES:offset].reshape(-1, PLATFORM_SLOTS, PLATFORM_FEATURES)
        hazards = observations[:, offset:].reshape(-1, HAZARD_SLOTS, HAZARD_FEATURES)
        return self.output_net(torch.cat((state, self.pool(tiles, self.tile_net),
                                          self.pool(hazards, self.hazard_net)), dim=1))
