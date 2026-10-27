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
from neuralset.events.study import EventsTransform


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
        val = images & subject.isin(split["validation_subjects"]) & filepath.isin(split["validation_images"])
        test = images & subject.isin(split["test_subjects"]) & filepath.isin(split["test_images"])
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
