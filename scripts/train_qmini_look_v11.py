"""QMini V11: one fresh PPO run for nine directions and push recovery."""
import argparse
from functools import partial
from math import pi
from pathlib import Path

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg

import train_qmini_birl_look as look
from qmini_training_log import training_log

DT = look.CONTROL_DT
STEPS = 24
ITERATIONS = 6500
# Progress, probability of moving, max push impulse / mass (m/s), step recovery.
# Keep a small moving bucket from step zero to exercise rate inputs.
STAGES = ((0., .02, 0., False), (.15, .75, 0., False), (.35, .75, .04, False),
          (.50, .75, .10, True), (.70, .75, .18, True), (.90, .75, .18, True))


def stage(env):
    progress = env.common_step_counter / env.grid_steps
    return next(row for row in reversed(STAGES) if progress >= row[0])


def directions(index):
    # Preserve V10's internal units (15 deg yaw, 30 deg pitch) for the IK grid.
    return torch.stack((index // 3 - 1, (index % 3 - 1) * .5), dim=-1)


def pose_index(start):
    return (start // 3) * 72 + 2 + (start % 3) * 3


def sample_grid(count, device, moving):
    start = torch.randint(9, (count,), device=device)
    start[torch.rand(count, device=device) < .15625] = 4  # 25% neutral in total
    hold = torch.rand(count, device=device) >= moving
    end = (start + torch.randint(1, 9, (count,), device=device)) % 9
    end = torch.where(hold, start, end)
    index = pose_index(start)
    return index, directions(start), directions(end), hold


def reset_grid(env, env_ids, total_steps):
    env.grid_steps = total_steps
    moving = stage(env)[1]

    def sample(count, device, random_start):
        return sample_grid(count, device, moving)

    look.reset_stance(env, env_ids, sampler=sample)


def trajectory(start, velocity, end, age, duration):
    """Cubic Hermite with continuous velocity when a command is superseded."""
    t = duration[:, None]
    u = (age[:, None] / t).clamp(0., 1.)
    diff = end - start
    pose = start + diff * u.square() * (3 - 2*u) + velocity * t * u * (1-u).square()
    rate = diff * 6*u*(1-u) / t + velocity * (1-u)*(1-3*u)
    return pose, rate


def make_cfg(num_envs, seed, *, iterations=ITERATIONS):
    cfg = look.make_look_cfg(num_envs, seed)
    terrain = cfg.scene.terrain.terrain_generator.sub_terrains["q2"]
    terrain.mixed_stance = False
    terrain.grid_stance = True
    cfg.episode_length_s = 12.
    cfg.terminations["time_out"].func = grid_timeout
    reset = cfg.events["reset_base"]
    reset.func = reset_grid
    reset.params = {"total_steps": iterations * STEPS}
    for key, weight in {"airborne": -1., "landing": -.4, "parallel": -1.,
                        "unneeded_step": -.25, "balance": .6}.items():
        cfg.rewards[key] = RewardTermCfg(func=look.term, weight=weight, params={"name": key})
    for key in ("pushed", "recovering", "parallel_error_deg", "moving", "single_support"):
        cfg.metrics[key] = MetricsTermCfg(func=look.look_metric, params={"name": key})
    return cfg


def grid_timeout(env):
    return env.episode_length_buf * DT >= env.qmini_birl.episode_duration


class GridEnv(look.LookEnv):
    def reset_rows(self, done):
        super().reset_rows(done)
        if not hasattr(self, "duration"):
            self.velocity = torch.zeros_like(self.goal)
            self.start_velocity = torch.zeros_like(self.goal)
            self.push = torch.zeros_like(self.goal)
            self.root = self.env.scene["robot"].body_names.index("base_link")
            for field in ("duration", "episode_duration", "interrupt", "next_push",
                          "push_end", "recovery_end", "lever"):
                setattr(self, field, torch.zeros_like(self.goal_age))

        self.velocity[done] = 0
        self.start_velocity[done] = 0
        self.push[done] = 0
        self.push_end[done] = self.recovery_end[done] = self.lever[done] = 0
        self.duration[done] = torch.empty_like(self.duration[done]).uniform_(1.3, 1.7)
        hold = self.env.look_hold[done]
        rnd = torch.rand((5, len(hold)), device=self.device)
        self.episode_duration[done] = torch.where(hold, 10. + 2*rnd[0], 4. + 6*rnd[0])
        self.interrupt[done] = torch.where(~hold & (rnd[1] < .2), .35 + .65*rnd[2], torch.inf)
        self.next_push[done] = torch.where(rnd[3] < .30, torch.inf, .45 + 2*rnd[4])

    def update_goal(self):
        pose, rate = trajectory(self.start_goal, self.start_velocity, self.end_goal,
                                self.goal_age, self.duration)
        self.goal.copy_(pose)
        self.velocity.copy_(rate)
        change = self.goal_age >= self.interrupt
        self.start_goal[change] = pose[change]
        self.start_velocity[change] = rate[change]
        # Reverse towards the original stance, preserving speed at the switch.
        self.end_goal[change] = self.env.look_start[change]
        self.goal_age[change] = 0
        self.interrupt[change] = torch.inf

    def settled_fraction(self):
        return torch.where(self.env.look_hold, 1., ((self.goal_age - self.duration) / .5).clamp(0, 1))

    def refresh_observations(self, done):
        super().refresh_observations(done)
        self.goal_rate.copy_(self.velocity)
        plan = torch.cat((self.goal, self.velocity, self.end_goal), dim=1)
        plan[:, 1::2] *= 2  # both planned axes in units of 15 degrees
        for history, offset in ((self.actor_history, 37), (self.critic_history, 52)):
            history[:, -1, offset:offset+6] = plan
            history[done, :, offset:offset+6] = plan[done, None]

    def apply_push(self):
        now = self.env.episode_length_buf * DT
        _, _, strength, stepping = stage(self.env)
        if strength:
            due = now >= self.next_push
            rnd = torch.rand((5, self.num_envs), device=self.device)
            angle = 2*pi*rnd[0]
            duration = (4 + (rnd[1]*17).floor()) * DT
            impulse = (self.weight / 9.81) * strength * (.25 + .75*rnd[2])
            force = torch.stack((angle.cos(), angle.sin()), 1) * (impulse/duration)[:, None]
            self.push[due] = force[due]
            self.lever[due] = (.12*rnd[3] - .04)[due]
            self.push_end[due] = (now + duration - .5*DT)[due]  # exclude the end tick despite rounding
            self.recovery_end[due] = self.push_end[due] + (1.5 if stepping else .45)
            self.next_push[due] = (now + 2 + 3*rnd[4])[due]
        active = now < self.push_end
        xy = self.push * active[:, None]
        force = torch.cat((xy, torch.zeros_like(now[:, None])), 1)
        torque = torch.stack((-xy[:, 1], xy[:, 0], torch.zeros_like(now)), 1)
        self.data.write_external_wrench(force[:, None], (torque*self.lever[:, None])[:, None],
                                        body_ids=[self.root])

    def step(self, actions):
        self.apply_push()
        return super().step(actions)

    def measure_reward(self):
        super().measure_reward()
        phase, _, _, stepping = stage(self.env)
        now = (self.env.episode_length_buf - 1) * DT
        recovery = now < self.recovery_end
        # Only external disturbances relax stance constraints. Deliberate
        # wobbling cannot buy a lower penalty or a pause in the command.
        free = recovery & stepping
        scale = 1. - .8 * free.float()
        metrics, rewards = self.look_metrics, self.reward_terms
        g, contact, _, _, _ = self.support_state()
        single = contact.sum(1) == 1
        parallel = 2 * metrics["toe_error_deg"]
        if stepping:
            width = ((metrics["width_cm"] - 32).abs() - 2).clamp_min(0.)
            stagger = (metrics["stagger_cm"] - 3).clamp_min(0.)
            relative = look.huber(width / 4) + look.huber(stagger / 5)
            # Re-anchor after a recovery step, never reward returning to spawn.
            feet = self.data.body_link_pos_w[:, self.ankle_ids, :2]
            self.stance_origin[free] = feet[free].mean(1)
            rewards["foot_position"] = scale * relative + .2 * (~free) * rewards["foot_position"]
        for key in ("foot_flatness", "body_motion", "height_range", "smooth"):
            rewards[key] *= scale
        for key in ("yaw_tracking", "pitch_tracking", "pose_tracking"):
            rewards[key] *= 1. - .55 * recovery.float()
        if phase >= .90:
            # Polish undisturbed motion without taxing emergency steps.
            rewards["smooth"] *= 1. + .25 * (~recovery)
            rewards["foot_flatness"] *= 1. + .25 * (~recovery)
        rewards.update(balance=g, parallel=scale * look.huber((parallel-3).clamp_min(0.) / 5),
                       airborne=(~contact.any(1)).float(), landing=metrics["impact"].clamp_max(5),
                       unneeded_step=single.float() * scale)
        metrics.update(pushed=(now < self.push_end).float(), recovering=recovery.float(),
                       moving=(self.velocity.norm(dim=1) > .001).float(),
                       parallel_error_deg=parallel, single_support=single.float())


class GridPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        action = self.actor(observation)
        return torch.cat((torch.zeros_like(action[:, :2]), action[:, 2:]), 1)


def export_grid(runner, output_dir):
    look.export_policy(runner, output_dir, adapter=GridPolicy, metadata={
        "task": "qmini_look_v11", "sdk": "requires V11 planner; not compatible with walking SDK",
        "frame": "0:2 errors / (15,30) deg; 37:43 planned angles, rates/s, final angles / 15 deg",
        "control_dt": str(DT), "zero_action_slots": "0:2",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/rsl_rl/qmini_look_v11"))
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("iterations and num-envs must be positive")
    if any(args.output_dir.glob("model_*.pt")) or (args.output_dir / "train.log").exists():
        parser.error("Choose a new output directory for a fresh run.")
    with training_log(args.output_dir):
        look.train(args, make_cfg=partial(make_cfg, iterations=args.iterations),
                   wrapper_type=GridEnv, export=export_grid)


if __name__ == "__main__":
    main()
