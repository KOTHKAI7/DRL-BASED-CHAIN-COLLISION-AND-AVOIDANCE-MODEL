# Shield Lateral Recovery Exception Tests v5

Phase 1 verification for the shield lateral-recovery exception patch.

## Red Test Evidence

Before the shield patch, `python -m pytest tests\test_recoverable_margin_shield_projection_diagnostic.py -q` failed with 10 failures. The failures showed the old shield API lacked target-lane gap/rear-closing inputs and preserved the old conservative hard-brake behavior under the residual geometry.

## Focused Unit Coverage

`tests/test_recoverable_margin_shield_projection_diagnostic.py` now covers:

- residual geometry preserves `accel=3;lateral=2`;
- keep-lane same-lane emergency still hard-brakes;
- unsafe target-front TTC blocks the exception;
- unsafe target-rear TTC blocks the exception;
- unsafe target-front gap blocks the exception;
- unsafe target-rear gap blocks the exception;
- missing target-lane fields default to conservative behavior;
- non-emergency caution behavior is unchanged;
- target rear closing dangerously blocks the exception;
- illegal lateral after legality defaults to hard braking.

## Required Verification Commands

| command | result |
| --- | --- |
| `python -m py_compile agents\chirp_safegraph_agent.py envs\sumo_env.py train.py` | PASS |
| `python -m py_compile safety\safety_shield.py` | PASS |
| `python verify_configs.py` | PASS, 18 config files validated |
| `python -m pytest tests\test_recoverable_margin_shield_projection_diagnostic.py -q` | PASS, 10 passed |
| `python -m pytest tests\test_recovery_aware_policy_objective.py -q` | PASS, 20 passed |
| `python -m pytest tests\test_gauntlet.py tests\test_sota_evidence_infra.py tests\test_metric_integrity.py -q` | PASS, 77 passed, 14 warnings |
| `python -m pytest tests\test_legality_vs_shield.py -q` | PASS, 1 passed |

## Gate Result

Phase 1 unit and regression gate: PASS.

Proceed to targeted recoverable_margin trace only if the shield exception firing audit confirms the exception fires only with fully safe target-lane evidence.

