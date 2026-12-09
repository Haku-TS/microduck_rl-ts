"""QMini BIRL's bounded mean for the rsl_rl Gaussian policy."""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn


class QMiniBirlPPO(PPO):
    """Use the original QMini bounds with rsl_rl's adaptive KL updates."""

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        # PPO assigns the adaptive rate before applying it to the optimizer.
        self._learning_rate = max(2e-5, min(1e-3, value))


class TanhMeanGaussianDistribution(GaussianDistribution):
    """Apply tanh to the Gaussian mean before sampling or deterministic inference."""

    def update(self, mlp_output: torch.Tensor) -> None:
        super().update(self.deterministic_output(mlp_output))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output.tanh()

    def as_deterministic_output_module(self) -> nn.Module:
        return nn.Tanh()

    def get_extra_state(self) -> str:
        # The weights have the same shape as older linear-mean checkpoints.
        return "tanh"

    def set_extra_state(self, state: str) -> None:
        if state != self.get_extra_state():
            raise ValueError(f"Invalid BIRL Gaussian mean type: {state!r}")
