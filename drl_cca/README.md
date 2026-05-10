# DRL-CCA

DRL-CCA is a highway connected-vehicle safety stack built around three preserved and additive paths:

- `ddqn`: the original single-agent benchmark path
- `mappo`: the current bridge path with 11D graph-augmented multi-agent observations and `MultiDiscrete([7, 2])`
- `safe_mappo`: the new flagship path with richer lane-aware state, explicit communication actions, legality checks, a discrete safety projection layer, and GRU risk heads

## Runtime

`train.py` is Linux/WSL only. Run it from inside the WSL filesystem, not from `/mnt/...`.

Recommended environment:

- Python 3.11 virtual environment
- SUMO installed and `SUMO_HOME` set
- PyTorch + Gymnasium + TraCI from `requirements.txt`
- Optional GPU + `sionna-rt` for RT-backed channel experiments

Install dependencies from inside WSL:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup/verify_setup.py
```

## Core Configs

Preserved paths:

- `configs/baseline.yaml`
- `configs/realistic.yaml`
- `configs/stress.yaml`
- `configs/v2_mappo_rician_smoke.yaml`
- `configs/v2_mappo_parallel_smoke.yaml`
- `configs/v2_mappo_rt.yaml`

New flagship and benchmark configs:

- `configs/safe_graph_mappo_smoke.yaml`
- `configs/safe_graph_mappo_realistic.yaml`
- `configs/safe_graph_mappo_legality_only.yaml`
- `configs/safe_graph_mappo_no_shield.yaml`
- `configs/ddqn_no_v2x.yaml`
- `configs/ddqn_degraded_v2x.yaml`
- `configs/no_agent.yaml`
- `configs/heuristic_aeb_ttc.yaml`
- `configs/heuristic_mobil_idm.yaml`

## Example Commands

Preserved DDQN baseline:

```bash
python train.py --config configs/baseline.yaml --max-steps 200
```

Preserved bridge MAPPO:

```bash
python train.py --config configs/v2_mappo_rician_smoke.yaml --max-steps 200
```

Flagship safe path:

```bash
python train.py --config configs/safe_graph_mappo_smoke.yaml --max-steps 200
```

Heuristic baselines:

```bash
python train.py --config configs/no_agent.yaml --test-episodes 1
python train.py --config configs/heuristic_aeb_ttc.yaml --test-episodes 1
python train.py --config configs/heuristic_mobil_idm.yaml --test-episodes 1
```

## Flagship Path

`safe_mappo` adds:

- lane-aware scene features for same-lane and adjacent-lane front/rear actors
- packet age, delay, SNR, confidence, and two-hop brake-wave features
- explicit communication actions: `silent`, `brake_alert`, `lane_intent`, `hazard_alert`, `yield_request`
- post-proposal lane legality checks
- a discrete safety projection layer that can block unsafe lane changes and clip acceleration
- auxiliary GRU risk heads for `rear_end_risk` and `lane_change_risk`

The control flow is:

```text
Perception/V2X -> policy proposal -> legality check -> safety shield -> SUMO action
```

## Logging

The episode logger preserves the existing benchmark columns and adds flagship safety metrics, including:

- `Illegal_Lane_Change_Attempt_Rate`
- `Masked_Lane_Change_Rate`
- `Shield_Intervention_Rate`
- `Shield_Override_Magnitude`
- `Target_Lane_TTC_Front_Min`
- `Target_Lane_TTC_Rear_Min`
- `Post_Shield_TTC_Min`
- `Mean_Step_Latency_ms`
- `P95_Step_Latency_ms`

`Masked_Lane_Change_Rate` is a post-proposal rejection metric. It is not pre-sampling action masking.
