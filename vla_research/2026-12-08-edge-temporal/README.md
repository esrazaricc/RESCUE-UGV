# RESCUE-VLA — Edge and temporal research update (2026-12-08)

Research snapshot, not a validated autonomous rescue product. Existing large-world victim and initial robot positions are unchanged. All physical-motion evidence is simulation only.

## Verified results

| Experiment | Result | Scope |
|---|---|---|
| Gemstone O1 ARM64 CPU / ONNX Runtime 1.20.1 | 364.45 ms median, 366.96 ms P95, 2.74 pipeline FPS, 99.41 MiB peak process RSS | 35 static images × 3; two threads, 320 input, 0.65 confidence |
| 32 semantic-labelled images | TP 13 / TN 11 / FP 3 / FN 5; accuracy 75%; precision 81.25%; recall 72.22%; F1 76.47% | Same-world held-out region; not independent final test; three unverified V4 review images excluded |
| Live RGB | 8/8 requests, median request latency 505.66 ms | Stationary Gazebo scene; inference on board, no motor commands |
| Live RGB + thermal + depth | 8/8 requests, 0 ms simulation stamp skew, 625.36 ms median request latency | Stationary positive scene; deterministic fusion, no calibrated localization or physical camera |
| Temporal V2 visual pretraining | RGB mask IoU 27.17%, RGB-D 32.18%; visibility accuracy 81.25% / 78.13% | 47 train / 16 validation / 32 test, 20 epochs, same world. Action policy NOT trained |
| Open-scene privileged teacher | 7 recorded steps; success limited to teacher pilot | Review required, training_eligible=false; oracle reporting, not learned autonomy |
| Large-world teacher | No authorized route at 1.15 m planning clearance | No robot movement; geometry audit only |
| V4 integrated run | Task success NOT verified | False-report risk; offline verification patch not a live validated mission |

## Repository layout

- `gemstone/`: ONNX export, offline benchmark, persistent SSH RGB stream and multimodal stream.
- `temporal_v2/`: RGB-D spatial encoder, thermal/LiDAR encoding, GRU policy, trajectory schema and trainer.
- `expert/`: isolated simulation-only privileged teachers. Ground truth is for training/evaluation only, never deployment input.
- `geometry_audit/`: diagnostic-only collision projection analysis; does not authorize movement.
- `v4_verification/`: historical identity/replay correction. Do not treat offline checks as live success.
- `evidence/`: recorded JSON reports; source images and raw arrays remain local. The derived geometry map is illustrative of the diagnostic grid, not a safe route.

## Reproduction and local data

This is a source/evidence snapshot, not a self-contained release. Original experiment ZIPs, team model weights, raw sensor images/arrays and full logs remain local. `SOURCE_MANIFEST.json` records source archive/member hashes and omitted binary files. References to samples/checkpoints in code and evidence require the corresponding original local files. Model hashes in board reports identify the actual deployed model. Do not train using the unreviewed teacher draft or runtime privileged coordinates.

On a configured WSL Ubuntu 24.04 / ROS 2 Jazzy / Gazebo Harmonic installation, use the original experiment instructions and virtual environment. Large-world planning requires SciPy as well as the original SDF/model assets. Scripts in this snapshot use `RESCUE_DOWNLOADS` (default `$HOME/Downloads`). For Gemstone scripts set `GEMSTONE_SSH_TARGET` to the authorized reservation target (`user@host`), `GEMSTONE_SSH_PORT` and optionally `GEMSTONE_SSH_KEY` to the local private-key path. Do not commit the key, endpoint, access tokens or `.env` files. Board Python dependencies used: numpy==1.26.4, onnxruntime==1.20.1, Pillow==10.4.0. Physical camera and TIDL were not validated. Connection settings were generalized for publication; the resulting scripts have syntax checks but have not been rerun on the real board.

## Next research milestones

1. Validate actual collision geometry and safe reachable observation points in the unchanged large world with Sevde.
2. Collect calibrated real expert trajectories with Sahra and improve detection with Arzu.
3. Train and evaluate the temporal policy using separate trajectories; run modality/history/language ablations.
4. Export the trained policy to ONNX and verify all AI inference on Gemstone, then evaluate closed-loop simulated autonomy.

Team simulation management delivery remains under review and is not merged into the main control system. TIDL, INT8, real camera, learned multimodal temporal actions and full rescue task success remain open.
