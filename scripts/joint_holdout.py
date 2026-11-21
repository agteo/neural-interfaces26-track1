"""A manifest-driven split for independent EEG-to-image transfer evaluation.

The default Xu2025 split puts every participant in every partition.  This
transform deliberately keeps only three *joint* participant/image cells:
training participants with training images, validation participants with a
separate validation gallery, and test participants with the public test
gallery.  Everything else is marked ``discard`` and cannot enter a loader.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from neuralset.base import Step
from neuralset.events import utils as events_utils
from neuralset.events.study import EventsTransform


def cap_repeats(events: pd.DataFrame, mask: pd.Series, cap: int) -> pd.Series:
    """True for the first ``cap`` masked events of each (subject, filepath), ordered by ``start`` when present.

    Shared by ``prepare_nb115.py`` (expected counts) and the split transform,
    so both select the same events.
    """
    chosen = events.loc[mask, ["subject", "filepath"] + (["start"] if "start" in events.columns else [])]
    if "start" in chosen.columns:
        chosen = chosen.sort_values(["subject", "filepath", "start"], kind="stable")
    keep_index = chosen.index[chosen.groupby(["subject", "filepath"], sort=False).cumcount() < cap]
    out = pd.Series(False, index=events.index)
    out.loc[keep_index] = True
    return out


class ConcatStudies(Step):
    """Generator step: run several study pipelines and stack their events (NB-087).

    Each entry is a full sub-pipeline (typically a ``Chain`` of a study source
    plus its own filters) that caches itself.  Subjects are study-prefixed
    (``Xu2025Alljoined/3``, ``Gifford2022Large/3``), so they cannot collide.
    Columns missing from one study are left empty; the split transform that
    follows rewrites ``split`` for every row.
    """

    studies: list[Step]

    def _run(self) -> pd.DataFrame:
        frames = [study.run() for study in self.studies]
        names = [set(frame["study"].dropna().unique()) for frame in frames]
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                if first & second:
                    raise RuntimeError(f"ConcatStudies: studies overlap: {first & second}")
        events = pd.concat(frames, ignore_index=True, sort=False)
        return events_utils.standardize_events(events, auto_fill=False)


class JointParticipantImageHoldout(EventsTransform):
    """Apply the explicit NB-017 participant and image split manifest."""

    manifest_path: Path

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        split = manifest["split"]
        out = events.copy()
        out["split"] = "discard"
        images = out["type"].eq("Image")
        subject = out["subject"]
        filepath = out["filepath"]

        train = images & subject.isin(split["train_subjects"]) & filepath.isin(split["train_images"])
        # Optional participant-specific training cells (NB-090 ceiling
        # diagnostic): these participants train on only the listed images.
        for cell in split.get("extra_train_cells", []):
            cell_mask = images & subject.isin(cell["subjects"]) & filepath.isin(cell["images"])
            cap = cell.get("max_events_per_subject_image")
            if cap is not None:
                # NB-115: keep only the first ``cap`` presentations of each
                # (participant, image), in recording order, so 81-repeat
                # stim_test images do not flood batches with duplicates.
                cell_mask &= cap_repeats(out, cell_mask, int(cap))
            train |= cell_mask
        val = images & subject.isin(split["validation_subjects"]) & filepath.isin(split["validation_images"])
        test = images & subject.isin(split["test_subjects"]) & filepath.isin(split["test_images"])
        if (train & val).any() or (train & test).any() or (val & test).any():
            raise RuntimeError("Joint holdout manifest assigns an event to two partitions")
        out.loc[train, "split"] = "train"
        out.loc[val, "split"] = "val"
        out.loc[test, "split"] = "test"

        expected = manifest["audit"]["expected_image_events"]
        actual = out.loc[images, "split"].value_counts().to_dict()
        for name in ("train", "val", "test"):
            if actual.get(name, 0) != expected[name]:
                raise RuntimeError(
                    f"Joint holdout manifest mismatch for {name}: "
                    f"expected {expected[name]}, got {actual.get(name, 0)}"
                )
        return out
