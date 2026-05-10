# Recoverable Margin Shield Unit Reproduction

Diagnostic-only unit fixture added:

- `tests/test_recoverable_margin_shield_projection_diagnostic.py`

The fixture calls `SafetyShield.apply` with the residual event geometry:

- proposed action: `accel=3;lateral=2`
- legality-applied lateral: `2`
- same-lane TTC: `0.9207156702049494`
- target-lane front/rear TTC: `inf`, `inf`
- shield config: `emergency_ttc_s=1.5`, `target_lane_ttc_s=2.0`, `hard_brake_idx=0`

Verified expected current behavior:

- reason code: `same_lane_emergency_ttc`
- projected action: `accel=0;lateral=2`
- lateral override flag: `0`
- target-lane safety fields remain safe, with post-shield TTC `inf` under the shield formula
- expected diagnostic classification: `shield_lateral_recovery_not_evaluated`

Verification command:

```powershell
python -m pytest tests\test_recoverable_margin_shield_projection_diagnostic.py -q
```

Result: `1 passed`.
