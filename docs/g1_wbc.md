# G1 bottle placement with SONIC

The G1 policy follows the instruction `pick up the bottle and put it on the red plate`. The optional [WBC submodule](https://github.com/Izimmi-Erwin/wbc/tree/9e4ef1e501cf483a68756a727adf1908e84492ba) contains the robot models, controller, bottle scene, PICO recorder, dataset tools, and π0.5 and GR00T training recipes. The [demo](https://github.com/Izimmi-Erwin/wbc/blob/9e4ef1e501cf483a68756a727adf1908e84492ba/docs/bottle-placement.webp) shows a successful π0.5 rollout.

## Prepare the scene

Run these commands at the FluxBisim root. The optional checkout takes about 1.3 GB before training data, dependencies, and checkpoints. For the five dual-arm tasks you can skip this guide entirely.

```bash
git submodule update --init --depth 1 -- wbc
export WBC_ROOT="$PWD/wbc"
```

If you already have the FluxBisim kitchen and plate in `assets/`, skip the download. Otherwise use the Hugging Face CLI to fetch the two directories with their textures. The [assets](https://huggingface.co/datasets/limxdynamics/FluxBisimAssets) are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

```bash
hf download limxdynamics/FluxBisimAssets --repo-type dataset \
  --revision 1a5b6336d7752c3b605b196ae9a4e159bef3c028 \
  --include 'environments/KitchenRoom/**' 'pick_place_fruit/plate/**' \
  --local-dir assets
```

```bash
./g1_wbc.sh setup
```

Setup checks the kitchen and plate USD files and links `wbc/FluxBisim/assets` to the shared `assets/` directory. Repeating it keeps the same link. An existing directory or conflicting link is left intact.

## Install the G1 environment

Follow the [pinned WBC setup guide (Chinese)](https://github.com/Izimmi-Erwin/wbc/blob/9e4ef1e501cf483a68756a727adf1908e84492ba/README.md) from the environment section. Keep the checkout above as `WBC_ROOT` and skip the second WBC clone and scene download. You still need the SONIC planner, TensorRT, ONNX Runtime, the compiled C++ controller, and a separate Isaac Sim 6 installation (tested with 6.2.0-rc.14). Set `ISAAC_ROOT` to that installation if it differs from `$HOME/isaacsim6`.

For training or inference, apply the Motion78 patch from the guide to a separate FluxVLA checkout at `4ee20da41695916d98c25c447e0ad81e6004165d`. Set `FLUXVLA_REPO_ROOT` to that checkout and optionally `VLA_PYTHON` to its interpreter. The default interpreter is `$FLUXVLA_REPO_ROOT/.venv-inference/bin/python`. Keep the original dual-arm environment separate.

## Collect demonstrations and train

Run each command in a separate terminal at the FluxBisim root after configuring PICO. Start Remote Vision in Listen mode before terminal 4.

| Terminal | Command |
| --- | --- |
| 1 | `./g1_wbc.sh capture` |
| 2 | `bash wbc/scripts/run-controller.sh` |
| 3 | `bash wbc/scripts/run-manager.sh` |
| 4 | `bash wbc/scripts/run-vision.sh` |
| 5 | `bash wbc/scripts/send-key.sh k` |

Follow the WBC guide for standing, reset, pose tracking, and the first token check. The recorder writes successful HDF5 demonstrations under `wbc/work_dirs/bottle_token_100/episodes/`. Run the conversion, normalization, and training steps in the guide with your own 100 demonstrations. The model takes three RGB views, a 46-dimensional state, and the instruction. Each predicted step contains 64 SONIC token values and seven commands per hand.

## Evaluate a trained policy

Stop manual capture, simulation, and controller processes first. The evaluator starts its own simulator, controller, inference service, and control bridge. It uses the WBC success detector and writes a separate results file. This task has no entry in the dual-arm leaderboard.

Provide a full training directory including its saved configuration, tokenizer, statistics, and token provenance. Set `BUNDLE` to that directory, `CKPT` to a weights file in its `checkpoints/` directory, and `CKPT_SHA256` to the digest recorded on the training machine. Demonstrations and fine-tuned weights are external to this repository.

```bash
./g1_wbc.sh eval --model pi05 \
  --bundle-dir "$BUNDLE" --checkpoint "$CKPT" --checkpoint-sha256 "$CKPT_SHA256" \
  --episodes 100 --episode-seconds 180 --output-dir "$PWD/wbc/artifacts/pi05_bottle"
```

For GR00T, select `--model gr00t`, supply the corresponding bundle and digest, and use a separate output directory. Run the same command again to resume an interrupted evaluation. Inspect `results.json` in the output directory for completed episodes, successes, and interruptions.
