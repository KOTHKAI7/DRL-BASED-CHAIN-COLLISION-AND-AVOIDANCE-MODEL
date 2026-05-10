# Mixed Vehicle Sizes Shield/Action Review

This review reads existing trace rows only. It does not tune CHIRP, change shield logic, modify legality semantics, or change benchmark parameters.

## Event Summary

- reviewed near-collision windows: `3`
- minimum event TTC: `0.684`
- minimum event gap: `4.089`
- maximum closing speed: `7.803`
- catastrophic loss: `no`

## Cause Counts

| likely_cause | count |
| --- | --- |
| shield_timing_issue | 2 |
| mixed_or_uncertain | 1 |

## Required Answers

1. Did the shield make the event worse, or did it intervene too late after the geometry was already tight?

The logged rows do not show that the shield made the event worse. They show shield overrides while TTC was already below 1.0s, so the supported classification is shield timing under already-tight mixed-size geometry.

2. Did raw CHIRP action create the risk before shield correction?

One event has a raw acceleration index that would increase following pressure, but the other event rows do not support a raw-action-only explanation. The best supported classification is mixed/uncertain for that row and shield-timing geometry for the others.

3. Is vehicle-size geometry central to the event?

Yes. The event vehicle is a motorcycle following a truck with tight gap and positive closing speed in all three rows.

4. Is the benchmark geometry plausible?

The trace shows a plausible hard following interaction rather than teleporting or collision injection, but it is tight enough that confirmatory should remain blocked until shield/action timing is reviewed.

5. Is this a CHIRP model issue, shield integration issue, benchmark geometry issue, or unresolved?

Unresolved shield/action interaction under tight mixed-size geometry. The trace is not sufficient to call this a broad CHIRP model weakness.

6. Should confirmatory remain blocked?

Yes. Confirmatory remains blocked because the mixed-size shield/action interaction is not resolved.

## Event Rows

| event_index | sim_time | vehicle_id | vehicle_type | leader_vehicle_type | min_ttc | min_gap | relative_speed | likely_cause | confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.6000000000000001 | V1 | motorcycle | truck | 0.9547621012364412 | 7.449533575673513 | 7.802502388842392 | shield_timing_issue | 0.64 |
| 2 | 0.7000000000000001 | V1 | motorcycle | truck | 0.9013832098196214 | 6.705609221577788 | 7.43924354095709 | mixed_or_uncertain | 0.60 |
| 3 | 1.1 | V1 | motorcycle | truck | 0.6841665311046543 | 4.088710729988179 | 5.976192263287935 | shield_timing_issue | 0.68 |