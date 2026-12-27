<p align="center">
  <img src="assets/replicant_logo.png" alt="Replicant logo" width="200" />
</p>

<h1 align="center">Replicant</h1>

<p align="center">
  A modular 2D/3D game engine and editor written in Rust.
</p>

## Overview

Replicant is a Rust workspace organized around composable engine crates, a Vulkan-backed renderer (`ash`), a GPUI-based editor, and WebAssembly scripting (`wasmtime`). It supports building with both Cargo and Bazel.

## Highlights

- **Rendering & Assets** — `replicant_rhi`, `replicant_gfx`, `replicant_gltf`, `replicant_assets`, and `replicant_text` with glTF loading, KTX2/Basis texture support, and optional shader hot-reload.
- **Physics & Kinematics** — `replicant_collision` (2D/3D broadphase, GJK/EPA, manifolds, tilemaps) and `replicant_kinematic`.
- **Scripting** — `replicant_scripting`, `replicant_script_sdk`, `replicant_script_macros`, and `replicant_script_build` powered by Wasmtime.
- **Editor & Publishing** — `replicant_editor`, `replicant_player`, `replicant_project`, and `replicant_publish` for authoring, running, and packaging scenes.
- **Core Runtime** — `replicant_app`, `replicant_platform`, and `replicant_io` built on the `cerberus` ECS.

## Building

```bash
# Build with Cargo
cargo build

# Run the editor
cargo run -p replicant_editor
```
