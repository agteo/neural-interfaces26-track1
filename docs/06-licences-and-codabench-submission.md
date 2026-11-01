# 06 — Licences and the Codabench submission process

This guide explains the two separate sets of terms involved in Track 01 and
the steps for uploading the completed NB-004 baseline. The status and dates
below were checked on October 24, 2026.

## Two different acknowledgements

The Alljoined dataset licence and the competition terms are separate. Accepting
one does not register you for the other.

### 1. Alljoined-1.6M dataset licence

The official [Alljoined-1.6M NEMAR page](https://nemar.org/dataset/nm000134)
publishes the dataset under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
NEMAR does not currently present a separate web checkbox for accepting this
licence.

Read the licence before downloading or using the dataset. In brief, it
requires attribution, restricts use to non-commercial purposes, and does not
allow distribution of modified material. The Creative Commons summary is not
legal advice; follow the complete licence and the dataset's published terms.

After personally reviewing and accepting those terms, acknowledge them to the
NeuralFetch downloader in the PowerShell session that will run the download:

```powershell
$env:ALLJOINED_ACCEPT_LICENCE = "1"
```

This variable is the downloader's local acknowledgement mechanism. It is not a
NEMAR account setting and does not submit a form. It lasts only for the current
PowerShell session, so set it again after opening a new terminal.

### 2. Neural Interfaces competition terms

The competition terms are accepted separately while registering on Codabench.
Once Codabench is available:

1. Sign in to Codabench.
2. Open the
   [Track 01 participation page](https://www.codabench.org/competitions/17974/#/participate-tab).
3. Review and accept the competition terms.
4. Click **Register**.
5. Complete the organizers'
   [registration form](https://forms.gle/p3t2V25nuQtVXyj9A), using the exact
   email address associated with the Codabench account.
6. Return to Track 01 and refresh the page until registration is approved.

If the competition portal is unavailable, the terms and registration controls
will not be visible. That is a platform-access problem, not evidence that the
dataset licence was missed.

## Current Codabench situation

On October 24, 2026, direct access to the Track 01 Codabench page timed out.
Do not rebuild the submission or retrain NB-004 because of a website outage.
Keep the tested ZIP and retry the registration page later.

The current
[official competition FAQ](https://neural-interfaces26.github.io/faq.html)
lists this revised schedule:

- registration and the warm-up close November 1, 2026 at 23:59 CET
  (UTC+01:00);
- no submissions are accepted November 2–4 during the phase transition;
- the sealed phase opens November 5, 2026 at 00:01 CET; and
- the sealed phase closes November 21, 2026 at 23:59 CET.

Use that live FAQ and the Codabench **Phases** page as the source of truth in
case the organizers revise the schedule again. These dates supersede the older
October dates in the local competition-kit checkout.

## Upload NB-004

NB-004 has already passed a local replay through the official Track 01
objective. Its upload package is:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-004\NB-004-seed33.zip
```

Its SHA-256 checksum is:

```text
39EF63DA28EB14E0A56D78310F64A4524AD6DF755F53FCAADF8FFBEDFE6E5BB3
```

The ZIP has the required flat layout—both files are at its root, with no extra
enclosing directory:

```text
NB-004-seed33.zip
├── submission.py
└── weights.pt
```

After registration is approved:

1. Open Track 01 **My Submissions**.
2. Select the active warm-up phase.
3. Upload `NB-004-seed33.zip`.
4. Leave the page open or return later; refreshing does not accelerate the
   evaluation queue.
5. Wait for the submission status to become **Finished**.
6. Record the official pooled Top-5 and any other displayed leaderboard
   metrics in the NB-004 experiment record.

If the submission fails, start with the first error in the ingestion log. Do
not repeatedly upload the same ZIP before understanding the error. An upload
accepted for evaluation may consume a quota slot, whereas organizer reruns
caused by a platform incident are handled by the organizers.

## Before shutting down

Nothing related to NB-004 needs to remain running overnight. The trained
checkpoint and tested ZIP are stored on disk. Closing PowerShell will clear the
temporary `ALLJOINED_ACCEPT_LICENCE` environment variable, which is expected;
set it again in the next session before downloading Alljoined-1.6M.
