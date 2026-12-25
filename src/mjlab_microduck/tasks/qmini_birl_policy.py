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


def mirror_look_actor(actor: torch.Tensor) -> torch.Tensor:
    """Reflect three SDK frames about the sagittal plane."""
    frames = actor.reshape(*actor.shape[:-1], 3, 43)
    mirrored = frames.clone()
    # Yaw error, roll, gyro x/z reverse. Pitch and gyro y are unchanged.
    mirrored[..., :7:2] *= -1
    # Joint positions, velocities and target errors all use mirrored axes.
    for start in (7, 17, 27):
        mirrored[..., start:start+5] = -frames[..., start+5:start+10]
        mirrored[..., start+5:start+10] = -frames[..., start:start+5]
    # V11 planned yaw, yaw rate and target yaw. V10 leaves these zero.
    mirrored[..., 37:43:2] *= -1
    return mirrored.reshape_as(actor)


def look_mirror_batch(env, obs=None, actions=None):
    """Actor-only mirror loss for rsl_rl. Never augment critic/PPO samples."""
    from tensordict import TensorDict

    batch = targets = None
    if obs is not None:
        actor = obs["actor"]
        values = torch.cat((actor, mirror_look_actor(actor)), dim=0)
        batch = TensorDict({"actor": values}, batch_size=values.shape[:-1])
    if actions is not None:
        reflected = torch.cat((actions[..., :2].flip(-1), -actions[..., 7:12],
                               -actions[..., 2:7]), dim=-1)
        targets = torch.cat((actions, reflected), dim=0)
    return batch, targets
