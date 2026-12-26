[![CI](https://github.com/TiernonRR/depth_keys/actions/workflows/tests.yml/badge.svg)](https://github.com/TiernonRR/depth_keys/actions/workflows/tests.yml)
[![Coverage](https://codecov.io/gh/TiernonRR/depth_keys/branch/main/graph/badge.svg)](https://app.codecov.io/gh/TiernonRR/depth_keys)
[![Documentation](https://img.shields.io/badge/Documentation-depth--keys-lightgrey)](https://depth-keys.readthedocs.io/en/latest/)
<!-- [![Downloads](https://api.pepy.tech/personalized-badge/depth-keys?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=PyPI%20Downloads)](https://pepy.tech/projects/depth-keys) -->
[![Stable version](https://img.shields.io/github/v/release/TiernonRR/depth_keys?label=stable)](https://github.com/TiernonRR/depth_keys/releases/)
[![Latest version](https://img.shields.io/github/v/release/TiernonRR/depth_keys?include_prereleases&label=latest)](https://github.com/TiernonRR/depth_keys/releases/)

# Install (GT PACE)

SSH into a PACE login node:

1. First, ensure you have PACE's anaconda module loaded. The latest version (as of 26-07-23) can be loaded via

    ```bash
    module load anaconda3/2023.03
    ```

2. Next, clone this repository to a convenient directory on PACE (it's advisable to have code in your project storage not home directory)

    ```bash
    git clone https://github.com/TiernonRR/depth_keys
    cd depth_keys
    ```

3. Install the depth-keys conda environment, by navigating the cloned repository and running,

    ```bash
    conda env create -f environment.yml
    ```

4. Fire up a bash terminal on a GPU-enabled node in interactive mode. Now, activate the new environment,

    ```bash
    module load anaconda3/2023.03
    conda activate depth-keys
    ```

5. Install the repository by running this in the cloned repo directory,

    ```bash
    pip install -e .
    ```

6. To ensure sleap-nn is compatible with this CUDA version install the appropriate intermediate libraries

    ```bash
    pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    ```

7. Run the following commands to ensure everything is working properly,

    ```bash
    markolab-cli --help
    markovids --help
    depth-keys --help
    ```

8. Now you will need to set some environment variables to point the code to the right things, add them to bashrc so they're loaded on compute nodes. Replace vim with your editor of choice (e.g. nano)

    ```bash
    vim ~/.bashrc
    ```

9. Point the following variables to appropriate places:

    ```
    # DEFAULT CONFIG, IN THE GITHUB REPO
    REPO_PATH=<path_to_your_repository>
    export DEPTHKEYS_CONFIG="${REPO_PATH}/example_configs/default/config.toml"
    export DEPTHKEYS_SKELETON="${REPO_PATH}/example_configs/default/skeleton.json"
    # Optional with three cameras. Leave unset to fit this session.
    # export DEPTHKEYS_TRANSFORM="/path/to/rigid_transforms.toml"
    export DEPTHKEYS_NODES="${REPO_PATH}/example_configs/default/nodes.toml"
    export DEPTHKEYS_INTRINSICS="<path_to_instrinsics_toml_from_cammy>"
    export DEPTHKEYS_CENTROID_MODEL="<path_to_centroid_model>"
    export DEPTHKEYS_CI_MODEL="<path_to_kp_model>"
    # CAMERA ID, APPENDED BY CAMMY TO RECORDED DATA BY DEFAULT, e.g. Lucid Vision Labs-HTP003S-001-224500508
    export DEPTHKEYS_REFERENCE_CAMERA="<camera_id>"
    ```

10. Reload your bash terminal and try running some basic commands.

# Process a directory

1. To process a directory, first convert your raw .dat file to .avi . 

    ```
    markolab-cli convert-dat-to-avi PATH_TO_DAT_FILE
    ```

    It is recommended to run without deleting the raw data until you are comfortable with all commands. If you wish to delete the original file after processing.

    ```
    markolab-cli convert-dat-to-avi --delete PATH_TO_DAT_FILE
    ```

    Note that the function will validate all data prior to deleting the original .dat file.

2. Once all .dat files have been converted, you can estimate 2d keypoints. Run this command from a GPU-enabled compute node.

    ```
    depth-keys compute-keypoints --compute-2d DIR_WITH_AVI_FILE
    ```

3. To convert the 3D keypoints to 3D, you can run the following on any node. 

    ```
    depth-keys compute-keypoints --compute-3d DIR_WITH_AVI_FILE
    ```
  
4. Finally, to render the output, run...

    ```
    depth-keys compute-keypoints --render DIR_WITH_AVI_FILE
    ```

5. Steps can be chained, e.g.,

    ```
    depth-keys compute-keypoints --compute-2d --compute-3d --render DIR_WITH_AVI_FILE
    ```

For data that includes a cable, such as fiber photometry recordings, use
`example_configs/default_cable/config_cable.toml` with the `nodes.toml`
and `skeleton.json` in the same directory. Set `DEPTHKEYS_CONFIG`,
`DEPTHKEYS_NODES` and `DEPTHKEYS_SKELETON` to these files. The config supplies
the depth filters and post-processing stages. The cable nodes and skeleton
files omit `snout`. Use your rig's camera intrinsics in either case.

### Checking timing and registration in a multiview merge

With the regular configuration, node and intrinsics paths set, use a session
directory containing `_proc` and `_bground`. The CLI uses version 1.
Both processing commands accept `--alignment-check`. You can also set the
policy via `DEPTHKEYS_ALIGNMENT_CHECK`.

```bash
depth-keys compute-keypoints --compute-3d --alignment-check strict SESSION
```

The **warn** default reports timing and registration concerns and keeps a
structurally valid merge. **Strict** raises an error when a concern needs
review and leaves the previous merged HDF5 and TOML files in place.
**Off** skips the multiview checks. Single-camera runs have no comparison
view. In Python pass `alignment_check="strict"` to
`Trial.compute_3d_keypoints` or `process_directory`.

Open `_proc/_kpoints_v1_3d/alignment_qc.json` for the latest checked merge
attempt. Check `status` (`pass`, `review`, or `failed`), `published`, `issues`
and any `error` first. A failed check can leave earlier merge files and
freshly computed per-camera caches in that directory. An unchecked rerun
marks a previous report as `skipped`. For legacy caches
with uncertain row order, regenerate in a working copy with `--force`.

* **Timing.** The check reads the named camera columns in
  `_proc/timestamps.txt`. Timestamps are in seconds. It records skipped IDs,
  different frame increments, the first affected AVI row (zero-based),
  elapsed device-time drift, median signed system-time difference and the
  95th percentile of absolute differences. Camera device clocks can have
  different origins. A shared gap breaks the movement comparison. A
  missing frame ID requires review under the default trigger policy.
  A missing system-time column requires review under either policy. A persistent
  system discrepancy of at least five rows also triggers review even
  when the 95th percentile stays within tolerance.
* **Motion.** Compare five-row XY displacements over offsets from −8 through
  +8 rows. Use a common set of tracked landmarks with camera axes aligned
  by the rotations. The test uses image positions and scores independently
  of the estimated depth. A positive shift means taking a later row from
  that camera to match the reference. An offset of two or more rows
  triggers review when the best correlation is at least 0.5 and improves
  on zero lag by at least 0.03. A peak at a search boundary may indicate a larger shift. A null result means insufficient motion,
  overlap or duration. A clock suggestion alone cannot establish exposure
  time. Review both measurements before changing the pairing.
* **Registration.** The check uses the reference and configured registration
  nodes in the TOML, the transforms actually written by Markovids and the
  calibrated depth backgrounds. It verifies camera identities and rigid
  transforms. It reports 3D distance, absolute optical Z discrepancy and
  image reprojection error against the reference before per-frame residual
  correction. Both scores must exceed 0.65. Fewer than 30 matched points
  or 10 shared rows requires review. A fresh fit requires three or more
  noncollinear, simultaneous points across all three views. Supplied
  transforms and session fits
  use the same check. Results include points used for fitting. Validate a
  suspect fit on held-out data or an independent target.
* **Integrity.** Fresh conversion places SLEAP predictions at their recorded
  frame indices and leaves unlabelled clock rows missing. Duplicate or
  out-of-range SLEAP indices and short video reads fail conversion. An invalid
  reference clock or an output timeline inconsistent with the inputs
  prevents publication even in warn mode. Reversed trigger labels fail
  under the default frame ID policy.

#### Optional timing correction for one camera

Camera pairing stays in original row order by default. To request a
correction in a working copy, run

```bash
depth-keys compute-keypoints --compute-3d --correct-camera-timing SESSION
```

In Python use `correct_camera_timing=True` in the 3D call. Direct
`compute-keypoints --compute-3d` runs the merge even on completed sessions
and reuses existing per-camera results unless forced. Camera timing
correction requires alignment checks. Use `--alignment-check strict` to
withhold merges that still have concerns. In warn mode, a declined correction leaves the
pairing unchanged and publishes a review warning.

When resuming with `create-kpoint-batch --compute-3d`, keep the same processing
flags. The batch generator checks the merged TOML, `alignment_qc.json` and
HDF5 headers for `--correct-camera-timing`, `--frame-id-qc relaxed` and
`--conservative-cable`. A successful timing check within tolerance counts
as complete. A legacy merge missing a requested result, an incompatible
trigger policy or a failed check still schedules a merge. Strict alignment
requires a pass. The batch generator checks for four nonempty MP4 files
with `--render --conservative-cable`. If only movies are missing it schedules
the paired rendering stage alone. With complete results it prints no job.

Use `--force` to rebuild the selected stages even when they are complete.
The scan does not detect changes to calibration, processing parameters or
source files, and does not decode movies or verify checksums. To repeat a
merge using existing camera caches, run `compute-keypoints` directly.

The adjustment requires a single non-reference camera with persistent
system-time skew and at least one other view agreeing with the reference.
Under strict trigger QC the frame IDs must advance together. The median skew proposes a constant
whole-row offset in either direction. There is no fixed duration limit.
At least 90% of all rows and 98%
of rows with uninterrupted support must match within the clock tolerance.
A second check compares five-row image displacements on the configured
fit points, allowing for in-plane rotation before the spatial fit.
The proposed offset needs correlation ≥0.5 and improvement ≥0.03 over zero.
Search ±9 rows about zero. For proposals of at least nine rows in either
direction, also search ±9 around the proposal. Both windows use the same
points within uninterrupted acquisition segments. The peak must be
within one row of the proposal and inside the search range. Check
`motion_before.search_ranges_inclusive` to see exactly which lags were
tested. Missing evidence or multiple suspects prevent correction.

Pairing moves all positions, heights and scores in the affected view
together in a temporary copy before registration and merging. No wrapping,
interpolation or trimming takes place. A gap, edge or failed timestamp
match makes that view unavailable for that output row. Other views, the
input camera files, timestamps and merged `device_timestamp_ref` stay on
the original timeline. Keep external signals such as photometry on their
existing reference clock. This operation cannot test synchronization of
an external signal.

In every checked multiview merge, `merged_keypoints.toml` carries a
`[time_alignment]` table with the decision, named cameras, original skew,
suggested and applied offsets, and the reference. It also records the
pre-fit motion check when available. Camera entries give the signed
residual skew and missing ranges after a correction. With
`applied_offset_rows = 4`, output row 100 uses source row 104, so that
observation moves **earlier** by four rows. The opposite sign is recorded
in `observation_shift_rows` and `observation_shift_ms`. The latter is
the measured median displacement on that camera's system clock.
`nominal_offset_ms` has the source-row sign and uses the recorded median
frame period. `median_skew_ms` and `median_skew_after_ms` are the camera
minus the reference before and after pairing. `max_skew_ms` limits each
retained pair's residual discrepancy. Unchanged views have zero applied
offset and `time_alignment.reference_shift_ms` stays zero.

**Isolated host clock reversals.** With `--correct-camera-timing`, strict QC
can publish a recording when a shifted camera's host clock briefly runs
backwards. Both samples at the bad step and every pair crossing it must
already be excluded. Valid pairs must bracket that window, with one skew
outlier, continuous triggers, frame indices and device clocks, and passing
motion and spatial checks. An unexplained repeated time, a reference reversal, clustered
events or any unrelated QC failure still requires review. The merge never
sorts or deletes reference rows.

`[time_alignment.host_clock]` in the merged TOML and the same table in
`alignment_qc.json` record the status, event count, affected row count and
event list. Each event identifies the camera, zero-based second source row
of the non-increasing step, signed step in milliseconds, and half-open output
interval `[output_start, output_stop)`. When available, it includes the first
and last affected reference triggers. In HDF5, `host_clock_affected` is a
boolean mask aligned with `frame_id` for both trajectories. Its attributes
include `status`, `event_count`, `affected_rows` and `reference_camera`.
An `isolated_reversal` keeps the pass decision and flags only the affected
rows. Ordinary missing samples and shifted edges are separate. A `review`
indicates an unresolved event, and `unavailable` indicates incomplete host
clock evidence. Older files without this table have unknown flags.

For an overlay, read the zero-based source map from the merged HDF5.
It includes boundary losses, verified repeats and any delayed exposures.
Check for missing samples before indexing the raw video.

```python
import h5py

with h5py.File("merged_keypoints.h5") as f:
    rows = f["source_row"]
    source = {camera: rows[i] for i, camera in enumerate(rows.attrs["cameras"])}
    # source[camera][output_row] is -1 when the view is unavailable.
```

#### Reusing a registration or refitting it

For a checked three-camera merge, supply a standalone camera-to-reference
transform TOML with `--transform-path` or `DEPTHKEYS_TRANSFORM`. The CLI
option takes precedence. In Python pass `transforms_path`. Omit the path
and unset the variable to fit the session directly.

With `warn` or `strict`, depth-keys checks the saved matrices on the paired
camera observations before merging. It keeps a valid registration and
checks that the merge used those exact matrices. An unreadable, mismatched
or non-rigid transform, excessive global offset, or excessive median 3D
or reprojection error triggers one new Markovids rigid fit. The new fit
uses the same camera pairing and must undergo the same checks. The saved
transform file stays unchanged. Averaging rotations element by element
can produce a non-rigid matrix, including in the bundled cable example.

Clock or motion discrepancies and insufficient tracking alone do not
trigger a refit. A new fit needs shared, noncollinear observations.
Strict mode withholds the merge if any check still needs review. Warn
mode can publish a structurally valid result marked `review`. Automatic
refitting is disabled with `off` and requires exactly three cameras.

Read `[registration_qc]` in `merged_keypoints.toml` to see what was used.

| `transform_source` | `refit_attempted` | Decision |
|---|---|---|
| `"supplied"` | `false` | Used the saved registration |
| `"session_fit"` | `false` | Fitted the session directly |
| `"session_fit"` | `true` | Rejected the supplied registration and fitted the session |

The table includes `supplied_file` when available and `supplied_issues` for
a rejected file. The actual matrices are in `[transforms]`. In
`alignment_qc.json`, compare `supplied_registration` (when measurable) with
`registration`. Check `published` and `issues` for the final decision.

#### Checking for a global spatial offset

The `[registration_qc]` table reports the transform source and the signed
camera-minus-reference XYZ offset in millimeters before per-frame correction.
It uses all jointly visible points with scores above 0.65. Take the median
per point over at least ten shared rows, then the componentwise median
across supported points. At least 30 pairs are required. Read the node list,
median scatter, change between halves when supported and median residual
if the offset were subtracted. An offset above the 3D limit triggers review.
Large scatter or a changing offset can indicate that a fixed translation
would leave substantial errors. The diagnostic never modifies a transform.

With either a supplied or a new transform,
the existing merge subtracts the mean XYZ offset from all points in a
non-reference view on frames with at least five shared points scoring
at least 0.6 after edge weighting. That step can absorb a translation on
supported frames. It cannot repair a rotation or a time mismatch. Check a
fresh fit on independent points or time blocks if the stored fit looks stale.

The following defaults are starting points for this rig. Adjust them in
the registration TOML for a different frame period, image scale or noise
level. Each limit must be positive and finite.

```toml
[alignment_checks]
max_skew_ms = 6.0
max_median_reprojection_px = 8.0
max_median_3d_mm = 10.0
```

### Acquisition triggers and photometry

With multiview checks enabled, join downstream data to the **reference
camera's original trigger numbers** in `merged_keypoints.h5` → `frame_id`
(int64, one per output row). The values include the original starting
number and gaps. Neither the AVI row nor `frame_index` is the trigger.
`device_timestamp_ref` remains on the original reference clock.

The `source_row` and `source_frame_id` datasets have shape (camera, row)
in the order of their `cameras` attribute and `time_alignment.source_cameras`
in the TOML. They identify the AVI row and trigger selected for each view.
A withheld row is −1 in both. An unavailable trigger column also gives −1
for that view's trigger. If the reference column is missing, warning mode
omits `frame_id` and sets `time_alignment.frame_id_preserved = false`.
Use `--alignment-check strict --frame-id-qc strict` for external sync.
This rejects incomplete trigger metadata. The default frame ID policy is
`strict`. The default for the separate alignment policy remains `warn`.

A timing correction may pair **different** trigger numbers. Inspect
`time_alignment.cameras.<camera>.different_trigger_rows`. If all views
must use identical triggers, omit `--correct-camera-timing` and check this
count is zero for each view with complete IDs. The flag is opt-in.

When a signal is already aligned to the reference trigger, join it
by recording and `frame_id`. Never apply the camera shift again. A
non-reference observation at a different trigger may matter for sharp
events. Check the per-view source IDs when that distinction matters.

### Recordings without external trigger joins

For behavior-only data with missing trigger columns, repeated labels,
counter resets or disagreement between counters, add `--frame-id-qc relaxed`
to `compute-keypoints` or `create-kpoint-batch`. For example, include these
flags alongside the usual session, calibration and node options.

```bash
--compute-3d --alignment-check strict --correct-camera-timing --frame-id-qc relaxed
```

Relaxing trigger labels requires checked multiview processing. When labels
are unreliable, each view must have source indices, device clocks and host
timestamps. Timing, motion and spatial checks must pass. Missing trigger
columns are allowed. Malformed or negative IDs, reversed source indices,
an invalid reference clock and ambiguous repeats still block publication.

If every camera AVI has exactly one fewer frame than `_proc/timestamps.txt`
has data rows, relaxed mode omits the last timestamp from the merge.
This assumes the missing image was at the end. The original clock and 2D
caches stay intact. Check `time_alignment.timestamp_rows_trimmed` in
`alignment_qc.json` or `merged_keypoints.toml` for the number omitted.
Unequal camera lengths, larger gaps and short reads during decoding still fail.

The merge keeps the original reference times and any available integer
labels for the retained rows, including duplicates. No ID is synthesized.
Use the zero-based HDF5 `reference_row` within a recording. In the matching
Segment export, join by `(session_uuid, reference_row)`. Check
`time_alignment.frame_id_qc` in the TOML or QC report for `mode`, `status`
(`clean`, `unreliable` or `missing`), the affected count and half-open output
ranges. The HDF5 mask `frame_id_affected` includes the suspect source row
and any output using that source row. Missing columns flag every row.
The per-camera `frame_id_issue_source_ranges` use original AVI rows. These
flags are independent of `host_clock_affected`. Keep the entire recording
out of trigger-based joins if its frame ID status is unreliable or missing.

#### Verified repeated camera frames

With `--frame-id-qc relaxed`, a physical copy can be excluded before timing,
registration, merging and cable processing. The source index, device time,
host time and decoded pixels must exactly match the previous AVI row, as
must the trigger if present. The common row clock must continue to advance.
An isolated duplicate label with fresh measurements does not remove an image.
Strict trigger QC still rejects either kind of duplicate.

When the next fresh image is on time, the remaining cameras support the
affected row. If the device stays one slot behind, `--correct-camera-timing`
is required. Fresh observations can then move to their measured clock slots
once, in order. Each move requires an independent, on-time view agreeing
within `max_skew_ms`. A missing slot
remains at catch-up or at the end. The reference image can change or be
absent while its output row, trigger label and clock stay fixed. Motion
checks use all shared pairs in these recordings, with the usual thresholds.

If the shared clock skips one frame during a one-frame delay, the merge
withholds the image that would cross the gap. The delayed camera's device
and host clocks must match the two-period step, its source index and
trigger must both advance by two, and normal delayed steps must bracket
the gap. The event records the excluded AVI rows in `gap_source_rows` and
the unavailable clock slots in `gap_missing_slots`, before any camera offset.

* The merged TOML and QC report record `time_alignment.repeated_frames`.
  Each event gives the camera, repeated AVI row, previous row, missing
  clock slot and affected half-open output range after any nominal offset.
* HDF5 `source_frame_repeated` indexes cameras and original AVI rows.
  `repeated_frame_affected` flags both the original row and the affected
  output interval. Follow `source_row` and `source_frame_id` to see what
  was actually used. Overlays omit unavailable reference images.
* `aligned_camera_count` counts available images before visibility and
  confidence checks for individual landmarks. If zero, the row remains
  and all XYZ are missing, including both smoothed fits.
* In Segment, inspect `repeated_frame_detected`, `repeated_frame_cameras`,
  `repeated_frame_affected`, `excluded_cameras`, `reassigned_cameras`,
  `aligned_camera_count`, `no_aligned_views` and the nullable
  `reference_source_row` and `reference_source_frame_id`. Use the
  unaffected row key when comparing trajectories.

### Opt-in conservative cable trajectory

This option is for the three-camera, 100 Hz, 640 × 480 Helios v1 cable
configuration. It needs undistorted, background-subtracted gray FFV1 video
in millimeters, the quarter-mm backgrounds, timestamps, trigger numbers
(unless relaxed above) and the corresponding 13-node cable predictions. The standard install
includes PyAV and SciPy. If you installed an earlier version, run
`python -m pip install -e .` once after updating. Only `--conservative-cable`
enables the additional trajectory.
On a **working copy** of a full session, set `SESSION` to the session folder
and `DEPTHKEYS_INTRINSICS` to its camera intrinsics file. From the repo root run

```bash
cfg=example_configs/default_cable
depth-keys compute-keypoints "$SESSION" \
  --compute-3d --conservative-cable --render --alignment-check strict \
  --config-path "$cfg/config_cable.toml" --node-path "$cfg/nodes.toml" \
  --skeleton-path "$cfg/skeleton.json" --intrinsics-path "$DEPTHKEYS_INTRINSICS"
```

Both trajectories use the same selected registration. Check
`alignment_qc.json`, including `published`
and `issues`, before using the results. The command replaces the merge on
success and reuses existing v1 camera caches. If those came from different
settings or their origin is uncertain, regenerate from matching v1 SLP files
with `--force` on a working copy. This also refreshes the derived 2D TOML
and array caches. The input AVI movies and SLP predictions are read-only
inputs to the 3D and rendering steps. Renders go to separate MP4 files.

* Add `--correct-camera-timing` only for a confirmed mismatch. The same
  pairing applies to the camera observations and the depth pixels used for
  recovery. The two output trajectories share the original `frame_id` vector.
* Both inputs to the comparison have the same timing and spatial registration.
  Original means the standard cable preset under those choices.
* Omit `--render` to compute only. To render an existing dual merge, keep
  `--render --conservative-cable` and omit `--compute-3d` and timing correction.
  In `_proc/renders`, the standard 3D movie is `matplotlib_render.mp4` and
  its companion is `matplotlib_render_conservative.mp4`. Corresponding overlays
  are `keypoints_overlay_v1.mp4` and `keypoints_overlay_v1_conservative.mp4`.
  Paired 3D movies use the first 10,000 rows by default. Overlays use the
  full reference video. Both pairs use matched limits, labels and triggers.
* Read `merged_keypoints_conservative` in `_proc/_kpoints_v1_3d/merged_keypoints.h5`
  for the new XYZ values in mm. `merged_keypoints_smooth` remains the
  original result. Confidence and raw fields retain their original meanings.
  A reader that selects only `merged_keypoints_smooth` still sees the preset.

The `guard_tapered` recipe uses a five-frame, local quadratic recovery for
suspect returns and edits only measurements more than 15 mm above a supported
surface within 15 mm of the viewing ray. A temporal pilot expands suspect
flags by two rows within continuous intervals. The final temporal fit uses
0.001 times the ordinary weight for upward discrepancies over 6 mm. The two
bone passes retain the usual initial scores. The correction fades over 30
rows toward the camera-repaired fit near holes and acquisition boundaries.
The ten fitted landmarks are torso and ears. Tail trajectories remain
identical to the original merge.

See the `conservative_cable` metadata table for counts and settings. The
`cable_suspect`, `cable_pilot_excess_mm`, `cable_downweighted` and
`cable_taper` arrays have (row, fitted node) shape. `cable_repaired_height_mm`
has (camera, row, fitted node) shape with NaN outside camera edits. Use the
`nodes` and `cameras` attributes for order. An individual output point can
change through neighboring frames or connected bones.
