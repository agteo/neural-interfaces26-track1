"""Launch the reproducible NB-005 seed-35 matched-hardware baseline on Windows."""

from __future__ import annotations

import argparse
import sys
import types
from datetime import datetime, timezone
from pathlib import Path


def _install_windows_resource_shim() -> None:
    """Provide the small Unix resource API used by NeuralBench on Windows."""
    if sys.platform != "win32":
        return

    import psutil

    resource = types.ModuleType("resource")
    resource.RUSAGE_SELF = 0

    def getrusage(_who: int) -> types.SimpleNamespace:
        memory = psutil.Process().memory_info()
        peak_bytes = getattr(memory, "peak_wset", memory.rss)
        return types.SimpleNamespace(ru_maxrss=peak_bytes / 1024)

    resource.getrusage = getrusage  # type: ignore[attr-defined]
    sys.modules["resource"] = resource


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()

    _install_windows_resource_shim()

    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import BenchmarkAggregator
    from neuralbench.plots._constants import DEFAULT_EVAL_MODE

    configs = build_experiment_configs(
        "eeg",
        "image",
        model="eegnet",
        dataset="xu2025alljoined",
        debug=args.debug,
        retry=args.retry,
        max_neuro_hours_per_epoch=1,
    )
    # NB-005 is the controlled seed-35 replication of NB-002 and NB-003.
    configs = [config for config in configs if config.get("seed") == 35]
    if len(configs) != 1:
        raise RuntimeError(f"Expected one seed-35 NB-005 configuration, got {len(configs)}")

    config = configs[0]
    config["seed"] = 35
    config["data.seed"] = 35
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    if sys.platform == "win32":
        config["data.num_workers"] = 0
    apply_cluster(config, None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / "NB-005" / stamp
    record_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = record_dir / "resolved-config.yaml"
    config.to_yaml(resolved_path)
    print(f"Resolved configuration: {resolved_path}", flush=True)
    print(config.to_yaml(), flush=True)

    aggregator = BenchmarkAggregator(
        experiments=configs,
        debug=args.debug,
        device="eeg",
        eval_mode=DEFAULT_EVAL_MODE,
    )
    aggregator.prepare()


if __name__ == "__main__":
    main()
