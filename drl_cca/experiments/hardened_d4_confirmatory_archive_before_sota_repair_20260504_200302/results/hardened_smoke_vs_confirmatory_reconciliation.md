# Hardened Smoke vs Confirmatory Reconciliation

This reconciles calibration, smoke, and confirmatory primary-safety signal using frozen artifacts only.

## Which Smoke Signals Survived Confirmatory

- Survived as discriminative confirmatory signal: `aggressive_cut_in`.
- Smoke-only signal: `dense_heterogeneous, mixed_vehicle_sizes`.
- `blackout_burst_loss` is not counted as survived because the confirmatory signal is CHIRP-only and needs trace review.
- `recoverable_margin` remains held or uninterpretable.

## Interpretation

- `aggressive_cut_in`: `stable_discriminative`; Only discriminative confirmatory CHIRP win; smoke signal survived.
- `blackout_burst_loss`: `needs_trace_review`; No no_agent primary signal; CHIRP-only borderline signal needs seed event timing.
- `dense_heterogeneous`: `smoke_only_signal`; Calibration/smoke no_agent signal did not survive confirmatory seeds.
- `mixed_vehicle_sizes`: `smoke_only_signal`; Geometry repair removed initial unfair pressure but confirmatory became too easy.
- `recoverable_margin`: `held_or_uninterpretable`; Held family stayed zero-zero; do not reinterpret as repaired.
