# Shield Exception Unit Results v5

Diagnostic fixture updated from the old expected behavior to the new formally justified behavior.

## Old Behavior Preserved as Historical Note

Before this patch, the residual recoverable_margin geometry produced:

- input ranked action: `accel=3;lateral=2`;
- same-lane TTC: `0.9207156702049494`;
- target-lane front/rear TTC: `inf`, `inf`;
- shield reason: `same_lane_emergency_ttc`;
- projected action: `accel=0;lateral=2`.

That old behavior is preserved in prior diagnostic artifacts and was not overwritten.

## New Expected Behavior

With complete safe target-lane evidence, the shield now returns:

- reason codes: `same_lane_emergency_ttc`, `lateral_recovery_preserved_under_same_lane_emergency`;
- output action: `accel=3;lateral=2`;
- `intervened=False`;
- target-lane post-shield TTC: `inf`.

Conservative behavior remains expected for keep-lane emergency, missing target-lane fields, unsafe target TTC, unsafe target gaps, dangerous target-rear closing speed, and illegal lateral after legality.

## Focused Result

Command:

```powershell
python -m pytest tests\test_recoverable_margin_shield_projection_diagnostic.py -q
```

Result: `10 passed`.

