"""THINGS-EEG1 (Grootswagers et al. 2022, OpenNeuro ds003825) as converted by
``scripts/prepare_nb101.py``, registered as the neuralset study ``Things1Derived``.

The raw dataset is 63-channel BrainVision at 1000 Hz, referenced online to Cz
(Cz itself not recorded).  ``prepare_nb101.py convert`` turns each participant
into ``<root>/eeg/sub-XX_eeg.fif``: Cz restored as the reference channel, average
reference, any other missing Xu2025 electrode interpolated, the 32 Xu2025
electrodes in Xu2025 order, resampled to 250 Hz.  The image events (one per
RSVP presentation, filepaths into the shared ``THINGS-images`` folder) are in
``<root>/events/sub-XX.parquet``.  This class only reads those files, so
the event table seen by the pipeline is exactly the one the split manifest
was counted on.

Import this module before building a config that names ``Things1Derived``
(registration happens on import; spawned workers re-import it by module name).
"""

from __future__ import annotations

import json
import typing as tp

import pandas as pd
from neuralset.events import study


class Things1Derived(study.Study):
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds003825/versions/1.2.0"
    licence: tp.ClassVar[str] = "CC0-1.0 (EEG); THINGS images under their own licence"
    description: tp.ClassVar[str] = (
        "THINGS-EEG1 RSVP recordings converted to the 32 Xu2025 electrodes (prepare_nb101.py)."
    )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        index = json.loads((self.path / "converted.json").read_text(encoding="utf-8"))
        for subject in sorted(index["subjects"], key=int):
            yield dict(subject=str(int(subject)))

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        sub = int(timeline["subject"])
        events = pd.read_parquet(self.path / "events" / f"sub-{sub:02}.parquet")
        eeg = {"filepath": str(self.path / "eeg" / f"sub-{sub:02}_eeg.fif"), "type": "Eeg", "start": 0.0}
        return pd.concat([pd.DataFrame([eeg]), events], ignore_index=True)
