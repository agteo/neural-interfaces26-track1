"""Launch the reproducible NB-001 NeuralBench baseline on Windows."""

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
        # NeuralBench treats non-macOS ru_maxrss as KiB.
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
        dataset="xu2024alljoined",
        debug=args.debug,
        retry=args.retry,
        max_neuro_hours_per_epoch=1,
    )
    # The full EEGNet preset expands seeds 33/34/35. NB-001 is seed 33 only;
    # NB-002 and NB-003 own the later controlled runs.
    configs = [config for config in configs if config.get("seed") == 33]
    if len(configs) != 1:
        raise RuntimeError(f"Expected one seed-33 NB-001 configuration, got {len(configs)}")

    config = configs[0]
    config["seed"] = 33
    config["data.seed"] = 33
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    if sys.platform == "win32":
        # Spawned Windows workers each re-import the full NeuralBench stack.
        # Single-process loading avoids minutes of startup per loader/epoch.
        config["data.num_workers"] = 0
    apply_cluster(config, None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / "NB-001" / stamp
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
