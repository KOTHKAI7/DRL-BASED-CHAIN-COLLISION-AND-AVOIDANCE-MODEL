from __future__ import annotations

from pathlib import Path

import yaml


def main() -> None:
    config_dir = Path(__file__).resolve().parent / "configs"
    config_paths = sorted(config_dir.glob("*.yaml"))
    for path in config_paths:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        assert isinstance(data, dict), f"{path.name} did not parse to a dict"
        assert "agent" in data, f"{path.name} missing agent block"
        assert "training" in data, f"{path.name} missing training block"
        if str(data.get("agent", {}).get("type", "")).lower() == "ddqn":
            assert data["network"]["input_dim"] == 5, f"{path.name} DDQN input_dim must stay 5"
        print(f"OK {path.name}")
    print(f"Validated {len(config_paths)} config files.")


if __name__ == "__main__":
    main()
