# Recoverable Margin Shield Projection Audit

Diagnostic-only audit for seed `45`, sim time `1.5` to `2.5`, vehicle `V1`. No benchmark, metric, threshold, baseline, ranker, legality, or shield behavior was changed.

## Decision Path Finding

- The ranked recovery action entering the environment was `accel=3;lateral=2;comm=1` at the residual event row.
- Legality allowed the right lane (`lane_keep;right`) and recorded no block reason.
- Same-lane TTC was below the emergency threshold: `0.920715670205 < 1.5`.
- Target-lane front/rear TTC and gaps were safe: front TTC `inf`, rear TTC `inf`, front gap `200 m`, rear gap `200 m`.
- The shield applied `same_lane_emergency_ttc`, projected longitudinal action from accel index `3` to hard-brake index `0`, and left lateral action `2` unchanged.
- The shield does not score lateral recovery candidates before the same-lane emergency longitudinal projection; it only blocks lateral motion when target-lane TTC is below `target_lane_ttc_s`.

## Full Versus No-Shield Window

- CHIRP full requested right-lane recovery from sim time `1.7` through `2.1`, but remained in lane `E0_0` through the collision event at `2.1`.
- CHIRP no-shield issued the same ranked right-lane recovery at sim time `1.8` and reached lane `E0_1` by `2` with no primary event.
- In this geometry, `accel=0;lateral=2` was less effective than `accel=3;lateral=2` because hard braking coincided with delayed or incomplete SUMO lane-change completion.

## Communication Finding

- The shield API does not take a communication action and cannot directly suppress communication.
- Rows with raw comm `1` and executed comm `0` are explained by the receiver-targeted communication screen before shield application.
- The matched no-shield run also had executed comm `0` in the recovery window, so communication suppression is not causal for the residual event.

## Classification

`shield_lateral_recovery_not_evaluated`

This is not classified as `shield_target_lane_margin_miscomputed`: target-lane margins were recorded as safe. It is not classified as `shield_comm_suppression_side_effect`: communication filtering occurred before shield and matched the no-shield run. It is not classified as `correct_shield_lane_change_unsafe`: the no-shield run completed the same lane recovery safely, and candidate scoring marked lateral recovery safe.

## Candidate Evidence

- Safe right-lane candidate rows at residual event: `9`.
- `legal_lane_change_right`, `raw_chirp_action`, and `post_shield_action` candidates all had safe target-lane evidence in the candidate dump.

## Artifacts

- `recoverable_margin_shield_projection_audit.csv`
- `recoverable_margin_chirp_full_vs_no_shield_window.csv`
- `recoverable_margin_shield_unit_repro.md`
- `shield_diagnostic_stop_decision.md`
