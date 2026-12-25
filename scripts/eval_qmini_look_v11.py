"""Evaluate a local checkpoint on 9 holds or all 72 ordered V11 transitions."""
import argparse
from pathlib import Path

import torch

import train_qmini_look_v11 as grid
from play_qmini_sdk_onnx import load_birl_actor


def reset_cases(env, env_ids, transitions):
    env.grid_steps = grid.ITERATIONS * grid.STEPS

    def cases(count, device, random_start):
        ids = torch.arange(env.num_envs, device=device) if env_ids is None else env_ids
        start = ids // 8 if transitions else ids
        end = (start + 1 + ids % 8) % 9 if transitions else start
        return grid.pose_index(start), grid.directions(start), grid.directions(end), start == end

    grid.look.reset_stance(env, env_ids, sampler=cases)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--v10", action="store_true", help="Mask V11 planner channels for a V10 baseline")
    parser.add_argument("--transitions", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--push", type=float, default=0., help="Signed horizontal impulse/mass (m/s) at 0.75 s")
    parser.add_argument("--sideways", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.seconds <= 10:
        parser.error("Use a duration of 2 to 10 seconds.")
    adapter = grid.look.DeploymentPolicy if args.v10 else grid.GridPolicy
    policy = adapter(load_birl_actor(args.checkpoint)).eval().to(args.device)
    n = 72 if args.transitions else 9
    cfg = grid.make_cfg(n, args.seed)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    reset = cfg.events["reset_base"]
    reset.func, reset.params = reset_cases, {"transitions": args.transitions}
    env = grid.look.ManagerBasedRlEnv(cfg, device=args.device)
    try:
        wrapper = grid.GridEnv(env)
        obs, _ = wrapper.reset()
        wrapper.duration.fill_(1.5)
        wrapper.episode_duration.fill_(11.)
        wrapper.interrupt.fill_(torch.inf)
        wrapper.next_push.fill_(torch.inf)
        failed = torch.zeros(n, dtype=torch.bool, device=args.device)
        tail = []
        for i in range(round(args.seconds / grid.DT)):
            if i == 50 and args.push:
                wrapper.push[:, int(args.sideways)] = wrapper.weight / 9.81 * args.push / (.15)
                wrapper.push_end.fill_(.90)
                wrapper.recovery_end.fill_(2.4)
                wrapper.lever.zero_()
            obs, reward, done, _ = wrapper.step(policy(obs["actor"]))
            failed |= done.bool()
            if not torch.isfinite(reward).all() or not torch.isfinite(obs["actor"]).all():
                raise ValueError("Nonfinite rollout")
            tail.append(torch.stack([wrapper.look_metrics[k] for k in
                                     ("yaw_error_deg", "pitch_error_deg", "parallel_error_deg")], -1))
        errors = torch.stack(tail[-33:]).mean(0)
        print("case  last 0.5s mean errors (deg): yaw pitch parallel")
        for i, row in enumerate(errors.tolist()):
            print(i, "terminated" if failed[i] else [round(v, 2) for v in row])
        print(f"Stayed up: {(~failed).sum().item()}/{n}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
