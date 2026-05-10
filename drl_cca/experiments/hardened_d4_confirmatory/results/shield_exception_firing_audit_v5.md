# Shield Exception Firing Audit v5

- Exception firings: `6`
- Unsafe exception firings: `0`
- Needs-review firings: `0`

Every exception firing required legal lateral action, same-lane emergency TTC, target front/rear TTC safe or infinite, target front/rear gaps above minima, and target rear closing speed within the configured bound.

| method | seed | sim_time | vehicle | same-lane TTC | target front gap | target front TTC | target rear gap | target rear TTC | target rear rel speed | classification |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| chirp_safegraph_full | 45 | 1.7000000000000002 | V1 | 1.24302224675 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
| chirp_safegraph_full | 45 | 1.8 | V1 | 1.15692468038 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
| chirp_safegraph_full | 45 | 1.9000000000000001 | V1 | 1.05692468038 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
| chirp_safegraph_full | 47 | 1.4000000000000001 | V1 | 1.09779197974 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
| chirp_safegraph_no_ranker | 45 | 1.7000000000000002 | V1 | 1.24302224675 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
| chirp_safegraph_no_ranker | 47 | 1.6 | V1 | 0.931664801919 | 200 | inf | 200 | inf | 0 | safe_lateral_recovery_exception |
