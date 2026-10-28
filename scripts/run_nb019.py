"""Full 200-image retrieval evaluation on a joint-holdout validation loader.

This launcher performs no optimization. It loads NB-018's validation-selected
checkpoint and treats the existing validation loader as the evaluator's loader.
The reserved test loader is never passed to Lightning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import joint_holdout  # noqa: F401 - registers manifest split for resolved config loading
from run_nb002 import _install_windows_resource_shim
from run_nb017 import EXPECTED_TIME_SAMPLES, PreStimulusZeroMask, SourceSubjectAdversary


NB018_ROOT = Path(r"C:\Users\alext\Documents\BCI\results\NB-018\20261027T080236657268Z")
NB018_CHECKPOINT = NB018_ROOT / "runs" / "nb-018-5406d71c9b06c7d3e6c1" / "best.ckpt"


class TeeStream:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_checkpoint(path: Path) -> dict:
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"epoch", "global_step", "state_dict"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"Not a Lightning model checkpoint; missing {sorted(missing)}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=NB018_CHECKPOINT,
                        help="NB-018 validation-selected best.ckpt")
    parser.add_argument("--experiment-id", default="NB-019",
                        help="Artifact and internal experiment identifier")
    parser.add_argument("--output", type=Path, help="Fresh NB-019 artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate sources; do not evaluate")
    parser.add_argument("--pre-stimulus-mask-samples", type=int, default=0,
                        help="Leading preprocessed samples zeroed for every evaluation forward pass")
    parser.add_argument("--subject-adversary-hidden-width", type=int,
                        help="Recreate this training-only 16-way adversary before strict checkpoint loading")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not 0 <= args.pre_stimulus_mask_samples < EXPECTED_TIME_SAMPLES:
        raise ValueError(
            f"--pre-stimulus-mask-samples must be in [0, {EXPECTED_TIME_SAMPLES})"
        )
    if args.subject_adversary_hidden_width is not None and args.subject_adversary_hidden_width < 1:
        raise ValueError("--subject-adversary-hidden-width must be positive")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    source_root = checkpoint.parents[2]
    # ``resolved-config.yaml`` is a human-readable dump and alphabetically
    # reorders Chain steps. Use the run-time config saved by NeuralBench, whose
    # ordered mapping preserves source -> filter -> split execution.
    source_config = checkpoint.parent / "config.yaml"
    source_manifest = source_root / "split-manifest.json"
    if not source_config.is_file() or not source_manifest.is_file():
        raise FileNotFoundError("NB-018 run-time configuration and split manifest must accompany checkpoint")
    state = read_checkpoint(checkpoint)
    adversary_keys = [key for key in state["state_dict"] if key.startswith("subject_adversary.")]
    if args.subject_adversary_hidden_width is None and adversary_keys:
        raise ValueError(
            "Checkpoint contains a source-subject adversary; pass its --subject-adversary-hidden-width "
            "so strict checkpoint loading can reconstruct the training-only head"
        )
    if args.subject_adversary_hidden_width is not None and len(adversary_keys) != 6:
        raise ValueError(
            "Expected six source-subject adversary tensors in the checkpoint, "
            f"found {len(adversary_keys)}"
        )
    import yaml

    source_config_data = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    source_steps = source_config_data["data"]["study"]["steps"]
    if list(source_steps) != ["source", "filter_stimuli", "split"]:
        raise RuntimeError(f"Unexpected study step order: {list(source_steps)}")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    audit = manifest.get("audit", {})
    if audit.get("overlap") != {"participants": 0, "images": 0}:
        raise ValueError("Refusing evaluation: source manifest does not prove zero split overlap")
    if args.check_only:
        print(f"{args.experiment_id} source checkpoint valid: epoch {state['epoch']}, step {state['global_step']}")
        print(json.dumps({"manifest_audit": audit, "checkpoint_sha256": sha256(checkpoint)}, indent=2))
        if args.pre_stimulus_mask_samples:
            probe = PreStimulusZeroMask(args.pre_stimulus_mask_samples)
            print(json.dumps({
                "pre_stimulus_mask_samples": args.pre_stimulus_mask_samples,
                "expected_time_samples": probe.expected_time_samples,
                "policy": "post-preprocessing; validation-only retrieval forward pass; shape preserved",
            }, indent=2))
        if args.subject_adversary_hidden_width is not None:
            print(json.dumps({
                "source_subject_adversary": {
                    "hidden_width": args.subject_adversary_hidden_width,
                    "checkpoint_tensor_count": len(adversary_keys),
                    "evaluation_policy": "reconstructed for strict checkpoint loading only; never called or given identity input",
                }
            }, indent=2))
        print(f"{args.experiment_id} preflight passed; no evaluation started.")
        return

    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results" / args.experiment_id / stamp
    args.output = args.output.resolve()
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    shutil.copy2(source_manifest, args.output / "source-split-manifest.json")
    log = (args.output / "evaluation.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"{args.experiment_id} artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    from neuralbench.main import Experiment

    config = source_config_data
    config["infra"]["folder"] = str(args.output / "runs")
    config["infra"]["mode"] = "retry"
    config["infra"]["cluster"] = None
    config["eval_only"] = True
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "full_retrieval", "version": 0, "flush_logs_every_n_steps": 1}
    config["data"]["num_workers"] = 0
    config["data"]["prefetch_factor"] = None
    config["data"]["persistent_workers"] = False

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}" + args.experiment_id.lower() + "-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    provenance = {
        "mode": "validation-only full retrieval; no optimizer or training batches",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": sha256(checkpoint),
        "source_checkpoint_epoch": state["epoch"],
        "source_checkpoint_step": state["global_step"],
        "source_runtime_config": str(source_config),
        "source_runtime_config_sha256": sha256(source_config),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "manifest_audit": audit,
        "loader_policy": "only loaders['val'] is passed to tester.test; loaders['test'] is never passed or evaluated",
        "gallery": "200 distinct validation images; two held-out validation participants",
        "pre_stimulus_mask": {
            "samples": args.pre_stimulus_mask_samples,
            "expected_time_samples": EXPECTED_TIME_SAMPLES,
            "policy": "post-preprocessing in every evaluation forward pass; shape preserved",
        },
        "source_subject_adversary": {
            "checkpoint_tensor_count": len(adversary_keys),
            "hidden_width": args.subject_adversary_hidden_width,
            "policy": "reconstructed only to load checkpoint state; not called in evaluation and receives no identity input",
        },
    }
    (args.output / "design.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    old_test = Experiment._test

    def validation_full_retrieval(self, loaders, best_model_path):
        assert self._brain_module is not None
        if args.subject_adversary_hidden_width is not None:
            # The classifier is unused by model_forward but must be registered
            # before Lightning restores a checkpoint that was trained with it.
            self._brain_module.subject_adversary = SourceSubjectAdversary(
                embedding_width=1536,
                hidden_width=args.subject_adversary_hidden_width,
                n_subjects=16,
            )
        if args.pre_stimulus_mask_samples:
            temporal_mask = PreStimulusZeroMask(args.pre_stimulus_mask_samples)
            original_forward_inputs = self._brain_module._forward_inputs

            def masked_forward_inputs(module, batch):
                inputs = original_forward_inputs(batch)
                inputs[module._input_name] = temporal_mask(inputs[module._input_name])
                return inputs

            self._brain_module._forward_inputs = MethodType(masked_forward_inputs, self._brain_module)
        tester = self.setup_trainer(is_test=True)
        raw = dict(tester.test(self._brain_module, dataloaders=loaders["val"], ckpt_path=str(checkpoint))[0])
        # The framework calls this a test loop to attach its full-retrieval
        # callback; rename every returned metric so artifacts cannot be
        # mistaken for a reserved-test result.
        return {
            key.replace("test/", "validation/") if key.startswith("test/") else key: value
            for key, value in raw.items()
        }

    Experiment._test = validation_full_retrieval
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "provenance": provenance}, indent=2), encoding="utf-8")
        print(f"{args.experiment_id} completed: validation full retrieval only; reserved test loader was not evaluated.")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc),
            "provenance": provenance}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment._test = old_test


if __name__ == "__main__":
    main()
