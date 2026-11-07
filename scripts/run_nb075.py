"""NB-075: compare selection policies from the fixed NB-074 checkpoint archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


NB074_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-074\20261105T035446648728Z")
CANDIDATE_DIR = NB074_ROOT / "runs" / "nb-074-fd87fe7d430db943b420" / "candidates"
PROXY_PROVENANCE = NB074_ROOT / "selected-checkpoint-provenance.json"
RUN_NB019 = Path(__file__).with_name("run_nb019.py")
TOP5 = "validation/full_retrieval/top5_acc_subject-agg"
TEST_TOP5 = "test/full_retrieval/top5_acc_subject-agg"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step(path: Path) -> int:
    return int(path.stem.split("=")[-1])


def archive() -> list[Path]:
    paths = sorted(CANDIDATE_DIR.glob("candidate-step=*.ckpt"), key=step)
    if len(paths) != 30:
        raise RuntimeError(f"Expected 30 NB-074 candidates, found {len(paths)}")
    return paths


def proxy_checkpoint() -> Path:
    path = Path(json.loads(PROXY_PROVENANCE.read_text(encoding="utf-8"))["selected_path"])
    if not path.is_file() or path.parent != CANDIDATE_DIR:
        raise RuntimeError("NB-074 proxy-selected checkpoint is missing or outside its candidate archive")
    return path


def evaluate(checkpoint: Path, partition: str, output: Path) -> dict:
    subprocess.run([
        sys.executable, str(RUN_NB019), "--checkpoint", str(checkpoint),
        "--experiment-id", "NB-075", "--output", str(output), "--partition", partition,
        "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24",
    ], check=True)
    return json.loads((output / "result.json").read_text(encoding="utf-8"))


def preflight_candidate(checkpoint: Path) -> None:
    subprocess.run([
        sys.executable, str(RUN_NB019), "--checkpoint", str(checkpoint),
        "--experiment-id", "NB-075", "--partition", "validation", "--check-only",
        "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24",
    ], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh NB-075 artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate sources; do not evaluate")
    args = parser.parse_args()
    if not NB074_ROOT.is_dir() or not CANDIDATE_DIR.is_dir() or not PROXY_PROVENANCE.is_file():
        raise FileNotFoundError("NB-075 requires the retained NB-074 root, candidates, and selection provenance")
    all_candidates, proxy = archive(), proxy_checkpoint()
    if args.check_only:
        preflight_candidate(all_candidates[0])
        print(f"NB-075 archive preflight passed: {len(all_candidates)} candidates")
        print(f"Batch-rank checkpoint: step {step(proxy)}, sha256={sha256(proxy)}")
        print("Full-gallery policy: max validation subject-aggregated Top-5; earliest step breaks ties.")
        print("Test policy: evaluate only the two preselected checkpoint paths once each.")
        return

    repo = Path(__file__).resolve().parents[1]
    output = args.output or repo.parent / "results" / "NB-075" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    shutil.copy2(NB074_ROOT / "split-manifest.json", output / "source-split-manifest.json")

    validation = []
    for checkpoint in all_candidates:
        result = evaluate(checkpoint, "validation", output / "validation" / f"step-{step(checkpoint):05d}")
        validation.append({"step": step(checkpoint), "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                           "top5_subject_agg": float(result[TOP5]),
                           "inv_norm_rank_subject_agg": float(result["validation/full_retrieval/inv_norm_rank_mean_subject-agg"])})
    full_gallery = max(validation, key=lambda row: (row["top5_subject_agg"], -row["step"]))
    selected = {"batch_rank": proxy, "full_gallery_top5": Path(full_gallery["checkpoint"])}
    tested, test_results = {}, {}
    for policy, checkpoint in selected.items():
        if checkpoint not in tested:
            tested[checkpoint] = evaluate(checkpoint, "test", output / "test" / f"step-{step(checkpoint):05d}")
        result = tested[checkpoint]
        test_results[policy] = {"step": step(checkpoint), "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                                "top5_subject_agg": float(result[TEST_TOP5]),
                                "inv_norm_rank_subject_agg": float(result["test/full_retrieval/inv_norm_rank_mean_subject-agg"])}
    summary = {"status": "completed", "source_nb074_root": str(NB074_ROOT),
               "source_manifest_sha256": sha256(NB074_ROOT / "split-manifest.json"),
               "selection_rules": {"batch_rank": "NB-074 retained proxy-selected checkpoint",
                                   "full_gallery_top5": "max validation subject-aggregated Top-5; earliest step breaks ties",
                                   "test": "one evaluation per distinct preselected checkpoint; no tuning after test access"},
               "validation_candidates": validation, "selected": {key: str(value) for key, value in selected.items()},
               "test_results": test_results}
    for name in ("selection-summary.json", "status.json"):
        (output / name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "result.json").write_text(json.dumps(test_results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(test_results, indent=2))


if __name__ == "__main__":
    main()
