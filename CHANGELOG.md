## [Unreleased] - 2026-12-23

### Features
- Add an optional Unitree G1 bottle placement workflow for SONIC demonstration capture and FluxVLA policy evaluation.

### Design Rationale
- Pin the WBC runtime as a submodule so dual-arm users can skip its robot assets and native dependencies. Both workflows share the kitchen and plate assets.

### Notes & Caveats
- G1 uses a separate Isaac Sim 6 environment. Collection requires PICO hardware and evaluation requires a trained policy bundle.
