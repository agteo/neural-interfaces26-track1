"""Full 200-image retrieval evaluation on a joint-holdout validation loader.

This launcher performs no optimization. It loads NB-018's validation-selected
checkpoint and treats the existing validation loader as the evaluator's loader.
The reserved test loader is never passed to Lightning.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import joint_holdout  # noqa: F401 - registers manifest split for resolved config loading
import torch
import torch.nn.functional as F
from run_nb002 import _install_windows_resource_shim
from run_nb017 import (
    EXPECTED_TIME_SAMPLES,
    MultiPositiveInfoNCELoss,
    PerWindowChannelNormalize,
    PreStimulusZeroMask,
    SourceSubjectAdversary,
)


NB018_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z")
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
    parser.add_argument("--partition", choices=("validation", "test"), default="validation",
                        help="Held-out loader to evaluate; default never loads the reserved test partition")
    parser.add_argument("--pre-stimulus-mask-samples", type=int, default=0,
                        help="Leading preprocessed samples zeroed for every evaluation forward pass")
    parser.add_argument("--per-window-channel-normalize", action="store_true",
                        help="Standardize every channel from its own window before any temporal mask")
    parser.add_argument("--expected-time-samples", type=int, default=EXPECTED_TIME_SAMPLES,
                        help="Expected EEG time-axis length; 120 for EEGNet and 256 for BENDR")
    parser.add_argument("--subject-adversary-hidden-width", type=int,
                        help="Recreate this training-only 16-way adversary before strict checkpoint loading")
    parser.add_argument("--objective", choices=("clip-single-positive", "multi-positive-infonce"),
                        default="clip-single-positive",
                        help="Loss module architecture expected by the source checkpoint")
    parser.add_argument("--contrastive-temperature", type=float, default=0.07,
                        help="Fixed temperature for --objective multi-positive-infonce")
    parser.add_argument("--ensemble-checkpoint", type=Path,
                        help="Second same-manifest checkpoint for normalized prediction averaging")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if args.expected_time_samples < 1:
        raise ValueError("--expected-time-samples must be positive")
    if not 0 <= args.pre_stimulus_mask_samples < args.expected_time_samples:
        raise ValueError(
            f"--pre-stimulus-mask-samples must be in [0, {args.expected_time_samples})"
        )
    if args.subject_adversary_hidden_width is not None and args.subject_adversary_hidden_width < 1:
        raise ValueError("--subject-adversary-hidden-width must be positive")
    if args.contrastive_temperature <= 0:
        raise ValueError("--contrastive-temperature must be positive")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    ensemble_checkpoint = (
        args.ensemble_checkpoint.resolve() if args.ensemble_checkpoint is not None else None
    )
    if ensemble_checkpoint is not None and not ensemble_checkpoint.is_file():
        raise FileNotFoundError(f"Ensemble checkpoint does not exist: {ensemble_checkpoint}")
    # ``resolved-config.yaml`` is a human-readable dump and alphabetically
    # reorders Chain steps. Use the run-time config saved by NeuralBench, whose
    # ordered mapping preserves source -> filter -> split execution.
    # A selected checkpoint lives directly under the run directory; NB-075
    # candidates live in its ``candidates/`` child. Support both retained
    # layouts while always using the run-time configuration.
    source_config = checkpoint.parent / "config.yaml"
    if not source_config.is_file():
        source_config = checkpoint.parent.parent / "config.yaml"
    source_root = source_config.parent.parent.parent
    source_manifest = source_root / "split-manifest.json"
    if not source_config.is_file() or not source_manifest.is_file():
        raise FileNotFoundError("Run-time configuration and split manifest must accompany checkpoint")
    state = read_checkpoint(checkpoint)
    ensemble_state = read_checkpoint(ensemble_checkpoint) if ensemble_checkpoint is not None else None
    loss_state_keys = [key for key in state["state_dict"] if key.startswith("loss.")]
    if args.objective == "multi-positive-infonce" and loss_state_keys:
        raise ValueError(
            "Multi-positive InfoNCE checkpoint unexpectedly contains loss parameters: "
            f"{loss_state_keys}"
        )
    if args.objective == "clip-single-positive" and "loss.temperature" not in loss_state_keys:
        raise ValueError(
            "Checkpoint has no stock ClipLoss temperature parameter; pass "
            "--objective multi-positive-infonce to rebuild its loss module before loading"
        )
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
    ensemble_manifest = None
    if ensemble_checkpoint is not None:
        ensemble_root = ensemble_checkpoint.parents[2]
        ensemble_manifest_path = ensemble_root / "split-manifest.json"
        ensemble_config_path = ensemble_checkpoint.parent / "config.yaml"
        if not ensemble_manifest_path.is_file() or not ensemble_config_path.is_file():
            raise FileNotFoundError(
                "Ensemble checkpoint must have its run-time config and split manifest alongside it"
            )
        ensemble_manifest = json.loads(ensemble_manifest_path.read_text(encoding="utf-8"))
        if ensemble_manifest != manifest:
            raise ValueError("Ensemble checkpoint does not use the exact same split manifest")
        primary_model_keys = {
            key: tuple(value.shape) for key, value in state["state_dict"].items()
            if key.startswith("model.")
        }
        ensemble_model_keys = {
            key: tuple(value.shape) for key, value in ensemble_state["state_dict"].items()
            if key.startswith("model.")
        }
        if primary_model_keys != ensemble_model_keys:
            raise ValueError("Ensemble checkpoint model state does not match the primary checkpoint")
    if args.check_only:
        print(f"{args.experiment_id} source checkpoint valid: epoch {state['epoch']}, step {state['global_step']}")
        print(json.dumps({"manifest_audit": audit, "checkpoint_sha256": sha256(checkpoint)}, indent=2))
        if args.pre_stimulus_mask_samples:
            probe = PreStimulusZeroMask(
                args.pre_stimulus_mask_samples, args.expected_time_samples
            )
            print(json.dumps({
                "pre_stimulus_mask_samples": args.pre_stimulus_mask_samples,
                "expected_time_samples": args.expected_time_samples,
                "policy": "post-preprocessing; validation-only retrieval forward pass; shape preserved",
            }, indent=2))
        if args.per_window_channel_normalize:
            normalizer = PerWindowChannelNormalize()
            probe = torch.arange(
                2 * 3 * args.expected_time_samples, dtype=torch.float32
            ).reshape(2, 3, args.expected_time_samples)
            normalized = normalizer(probe)
            if not torch.isfinite(normalized).all() or not torch.allclose(
                normalized.mean(dim=-1), torch.zeros(2, 3), atol=1e-6
            ):
                raise RuntimeError("Per-window channel normalization preflight failed")
            print(json.dumps({
                "per_window_channel_normalize": True,
                "std_floor": normalizer.std_floor,
                "policy": "post-preprocessing, before temporal masking, validation-only retrieval; no identity or cross-window state",
            }, indent=2))
        if args.subject_adversary_hidden_width is not None:
            print(json.dumps({
                "source_subject_adversary": {
                    "hidden_width": args.subject_adversary_hidden_width,
                    "checkpoint_tensor_count": len(adversary_keys),
                    "evaluation_policy": "reconstructed for strict checkpoint loading only; never called or given identity input",
                }
            }, indent=2))
        if args.objective == "multi-positive-infonce":
            print(json.dumps({
                "objective": args.objective,
                "temperature": args.contrastive_temperature,
                "checkpoint_loss_state_keys": loss_state_keys,
                "evaluation_policy": "reconstruct parameter-free objective module before strict checkpoint loading",
            }, indent=2))
        if ensemble_checkpoint is not None:
            print(json.dumps({
                "ensemble_checkpoint": str(ensemble_checkpoint),
                "ensemble_checkpoint_sha256": sha256(ensemble_checkpoint),
                "ensemble_checkpoint_epoch": ensemble_state["epoch"],
                "ensemble_checkpoint_step": ensemble_state["global_step"],
                "policy": "L2-normalize each prediction, average, then L2-normalize; validation only",
            }, indent=2))
        print(f"{args.experiment_id} {args.partition} preflight passed; no evaluation started.")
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
        "mode": f"{args.partition}-only full retrieval; no optimizer or training batches",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": sha256(checkpoint),
        "source_checkpoint_epoch": state["epoch"],
        "source_checkpoint_step": state["global_step"],
        "source_runtime_config": str(source_config),
        "source_runtime_config_sha256": sha256(source_config),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "manifest_audit": audit,
        "loader_policy": (
            "only loaders['val'] is passed to tester.test; loaders['test'] is never passed or evaluated"
            if args.partition == "validation" else
            "only loaders['test'] is passed to tester.test after checkpoint selection; loaders['val'] is not evaluated"
        ),
        "gallery": "200 distinct validation images; two held-out validation participants",
        "pre_stimulus_mask": {
            "samples": args.pre_stimulus_mask_samples,
            "expected_time_samples": args.expected_time_samples,
            "policy": "post-preprocessing in every evaluation forward pass; shape preserved",
        },
        "per_window_channel_normalization": {
            "enabled": args.per_window_channel_normalize,
            "std_floor": 1e-4 if args.per_window_channel_normalize else None,
            "policy": (
                "post-preprocessing, before temporal masking, every evaluation forward pass; "
                "no identity or cross-window state"
                if args.per_window_channel_normalize else "disabled"
            ),
        },
        "source_subject_adversary": {
            "checkpoint_tensor_count": len(adversary_keys),
            "hidden_width": args.subject_adversary_hidden_width,
            "policy": "reconstructed only to load checkpoint state; not called in evaluation and receives no identity input",
        },
        "objective": {
            "name": args.objective,
            "temperature": args.contrastive_temperature if args.objective == "multi-positive-infonce" else None,
            "checkpoint_loss_state_keys": loss_state_keys,
            "policy": "reconstructed before strict state loading; loss is evaluated for logged test loss only",
        },
        "ensemble": None if ensemble_checkpoint is None else {
            "checkpoint": str(ensemble_checkpoint),
            "checkpoint_sha256": sha256(ensemble_checkpoint),
            "checkpoint_epoch": ensemble_state["epoch"],
            "checkpoint_step": ensemble_state["global_step"],
            "manifest_sha256": sha256(ensemble_checkpoint.parents[2] / "split-manifest.json"),
            "policy": "L2-normalize each prediction, arithmetic mean, L2-normalize ensemble; no trainable parameters or state",
        },
    }
    (args.output / "design.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    old_test = Experiment._test

    def partition_full_retrieval(self, loaders, best_model_path):
        assert self._brain_module is not None
        if args.objective == "multi-positive-infonce":
            # NB-043 replaced stock ClipLoss with a parameter-free loss
            # module. It must be recreated before strict Lightning state
            # loading, even though retrieval itself uses model predictions.
            self._brain_module.loss = MultiPositiveInfoNCELoss(
                temperature=args.contrastive_temperature
            )
        if args.subject_adversary_hidden_width is not None:
            # The classifier is unused by model_forward but must be registered
            # before Lightning restores a checkpoint that was trained with it.
            self._brain_module.subject_adversary = SourceSubjectAdversary(
                embedding_width=1536,
                hidden_width=args.subject_adversary_hidden_width,
                n_subjects=16,
            )
        if args.per_window_channel_normalize or args.pre_stimulus_mask_samples:
            window_normalizer = PerWindowChannelNormalize() if args.per_window_channel_normalize else None
            temporal_mask = PreStimulusZeroMask(
                args.pre_stimulus_mask_samples, args.expected_time_samples
            ) if args.pre_stimulus_mask_samples else None
            original_forward_inputs = self._brain_module._forward_inputs

            def transformed_forward_inputs(module, batch):
                inputs = original_forward_inputs(batch)
                neuro = inputs[module._input_name]
                if window_normalizer is not None:
                    neuro = window_normalizer(neuro)
                if temporal_mask is not None:
                    neuro = temporal_mask(neuro)
                inputs[module._input_name] = neuro
                return inputs

            self._brain_module._forward_inputs = MethodType(transformed_forward_inputs, self._brain_module)
        if ensemble_checkpoint is not None:
            # Registering the second model on BrainModule would make strict
            # loading expect its tensors in the primary checkpoint. Keep it in
            # this closure instead and explicitly hold it in eval mode.
            secondary_model = copy.deepcopy(self._brain_module.model)
            secondary_state_dict = {
                key.removeprefix("model."): value
                for key, value in ensemble_state["state_dict"].items()
                if key.startswith("model.")
            }
            secondary_model.load_state_dict(secondary_state_dict, strict=True)
            secondary_model.eval()

            def ensemble_model_forward(module, batch):
                inputs = module._forward_inputs(batch)
                primary_prediction = module.model(**inputs)
                secondary_parameter = next(secondary_model.parameters(), None)
                if (
                    secondary_parameter is not None
                    and secondary_parameter.device != primary_prediction.device
                ):
                    secondary_model.to(primary_prediction.device)
                secondary_prediction = secondary_model(**inputs)
                if primary_prediction.shape != secondary_prediction.shape:
                    raise RuntimeError(
                        "Ensemble checkpoints produced different prediction shapes: "
                        f"{tuple(primary_prediction.shape)} and {tuple(secondary_prediction.shape)}"
                    )
                return F.normalize(
                    F.normalize(primary_prediction, dim=-1)
                    + F.normalize(secondary_prediction, dim=-1),
                    dim=-1,
                )

            self._brain_module.model_forward = MethodType(
                ensemble_model_forward, self._brain_module
            )
        tester = self.setup_trainer(is_test=True)
        loader = loaders["val"] if args.partition == "validation" else loaders["test"]
        raw = dict(tester.test(self._brain_module, dataloaders=loader, ckpt_path=str(checkpoint))[0])
        if args.partition == "test":
            return raw
        # The framework calls this a test loop to attach its full-retrieval
        # callback; rename every returned metric so artifacts cannot be
        # mistaken for a reserved-test result.
        return {
            key.replace("test/", "validation/") if key.startswith("test/") else key: value
            for key, value in raw.items()
        }

    Experiment._test = partition_full_retrieval
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "provenance": provenance}, indent=2), encoding="utf-8")
        print(f"{args.experiment_id} completed: {args.partition} full retrieval only.")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc),
            "provenance": provenance}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment._test = old_test


if __name__ == "__main__":
    main()
