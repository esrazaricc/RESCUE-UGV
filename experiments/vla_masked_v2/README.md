# RESCUE-VLA Masked V2

Development snapshot: 2026-12-13

## Components

- rescue_v4_memory_adapter_v1.py
- rescue_vla_masked_v2.py
- rescue_vla_masked_export_v2.py
- rescue_vla_v8_train_v1.py

## Architecture

V4 ground and aerial perception
-> partial spatial memory
-> feature validity mask
-> temporal VLA
-> proposed action and target scores

Supervisor and Nav2 integration remain pending.

## Dependencies

Existing VLA modules are located in fusion_v3_dev/.

Add that directory to PYTHONPATH when running
these experimental scripts.

External model weights, runtime files, datasets
and checkpoints must be supplied separately.

## Gemstone O1 results

- ARM64 CPU inference verified.
- Aerial FP32 320 speedup: approximately 2.85x.
- Reference matched observations retained: 24/24.
- Legacy VLA numeric platform parity: 60/60.
- Joint replay latency P50: 1236.15 ms.
- Joint replay latency P95: 1255.17 ms.
- Peak RSS: 164.96 MiB.

The joint benchmark used one unique paired
sensor sample and archived candidate features.
It was not an autonomous mission test.

## Local masked VLA V2

- V4 perception adapter: PASS.
- Six paired rows, one unique sensor input.
- Four active multimodal candidate slots.
- One RGB-only candidate retained for review.
- Legacy numeric parity: 3/3.
- Unknown-value invariance: PASS.
- Candidate permutation: PASS.
- Original weights unchanged during migration.
- Current V4 features connected in shadow mode.
- Masked ONNX export verification pending.

## Expert dataset V8_11

- Total records: 118.
- Episodes: 61.
- Scenes: 3.
- Train: 83.
- Validation: 17.
- Test: 18.

Action distribution:
EXPLORE 23, VERIFY 33, APPROACH 30,
REPORT 31, STOP 1.

Aerial thermal and depth training data are missing.

## V8 training diagnostic

Trainable parameters: 5214.
Best epoch: 6.

Validation accuracy:
- Baseline: 1/17 (5.88%).
- Updated: 10/17 (58.82%).

Four-class macro F1:
- Baseline: 0.07143.
- Updated: 0.62013.

Updated validation class results:
- EXPLORE: 1/1.
- VERIFY: 4/4.
- APPROACH: 5/6.
- REPORT: 0/6.
- STOP: no validation support.

Legacy active prediction agreement: 15/50.
Legacy STOP predictions retained: 6/38.
Blank instruction abstention: 10/10.

The updated model exhibits significant regression
in previously learned STOP behavior.

This checkpoint is experimental and must not
replace the existing reference checkpoint.

Held-out test records used: 0.

## Navigation evidence

Separate Sahra navigation tests demonstrated:
- Route planning.
- Controlled route execution.
- Goal cancellation.
- Safe stopping.
- Replanning from the stopped pose.

Execution of the post-cancellation route and
integrated autonomous recovery remain pending.

## Next milestones

1. Rehearsal training and STOP retention.
2. REPORT classification improvement.
3. Independent scene evaluation.
4. Aerial multimodal expert dataset.
5. Temporal sequence supervision.
6. Geometric registration and target association.
7. Supervisor and Nav2 integration.
8. Gemstone masked-model verification.

## Safety status

registration_validated: false
deployment_ready: false
motion_authorized: false

No model output directly authorizes motion.
Do not disable Watchdog or Collision Monitor.

## V8 rehearsal learning diagnostic

- Total training records: 143.
- V8 expert train records: 83.
- Best candidate accuracy: 10/17.
- Epoch 5 legacy STOP retention: 37/38.
- Epoch 5 legacy action agreement: 47/50.
- Epoch 5 REPORT recall: 2/6.
- Blank instruction abstention: 10/10.
- No epoch satisfied the complete retention gate.
- Initial checkpoint retained.
- Training selected: false.
- Held-out test records used: 0.
- Deployment ready: false.
- Motion authorized: false.

Script: rescue_vla_v8_rehearsal_v2.py
