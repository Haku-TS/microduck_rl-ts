# QMini V10 head turning

QMini turns its torso to look left, right, up and down. The initial hardware test
with checkpoint 2200 confirmed standing and joystick control. Vertical joystick
control was reversed, and large pitch commands caused falls. This snapshot
preserves the tested mapping and does not establish a safe pitch range.

## Run record

The mixed run used 4096 environments and seed 42. Training stopped at iteration
2228 of 5000. The last saved checkpoint was `model_2200.pt` (SHA-256
`590775b34519494af7123e0319ffe43420cd59ba391c3fd6f396cc593b8a2b5a`).
Weights and logs are local artifacts. V10 uses the checked-in V8 fixed-ankle
reference grid with 32 cm ankle spacing.

Training command for a new run in a fresh output directory, subject to the
training instructions in AGENTS.md:

```sh
uv run python scripts/train_qmini_birl_look.py --num-envs 4096 --iterations 5000 --seed 42 \
  --output-dir logs/rsl_rl/qmini_birl_look_v10_new
```

## Replay and SDK export

```sh
run=logs/rsl_rl/qmini_birl_look_v10_mixed_seed42
uv run python scripts/play_qmini_turn.py --model "$run/model_2200.pt" --episode
uv run python scripts/export_qmini_look_sdk.py "$run/model_2200.pt"
```

For export, place the original RoboTamerSdk4Qmini walking model at
`policies/qmini_sdk_org_walk.onnx` for interface validation. The exporter writes
`sdk/policy.onnx` inside the run directory. It converts the SDK's walking
commands into angle errors using the measured attitude and joint positions.
The training script's own ONNX export expects angle errors directly.
