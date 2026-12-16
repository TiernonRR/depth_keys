Apply Z to an existing merge
============================

Use ``depth-keys apply-z`` after the original 3-D merge and a complete
:doc:`surface` run on the same recording. This is an optional export for
readers of ``_proc/_kpoints_v1_3d/merged_keypoints.h5``. Run it before
any downstream merge. A later 3-D registration can recreate the old file.
Previously combined results or rendered videos need a fresh run.

Stage first
-----------

Use a checked transform and the same prediction version. The output
directory must be new and outside the session. The exporter stages
``merged_keypoints.h5``, an unchanged ``merged_keypoints.toml`` and the
reference camera's background TIFF when present. It looks beside the
original HDF5 file first, then in the session's ``_bground`` directory.
If neither contains the TIFF, the exporter warns and still writes the
HDF5 and TOML. Supply the matching TIFF before merging the staged folder.

.. code-block:: sh

   depth-keys recover-z /data/session_001 \
     --transform-path /calibration/checked.toml \
     --output /analysis/session_001.surface.h5
   depth-keys apply-z /data/session_001 \
     --surface /analysis/session_001.surface.h5 \
     --output-dir /analysis/session_001-candidate

The exporter checks the session, version, sync metadata digest, camera
set, reference camera, full frame indices, acquisition IDs and reference
timestamps. Reference times must match within one microsecond. Landmarks
are matched by name. Either list may be a subset of the other, as when a
cable preset omits the snout. Unselected nodes pass through unchanged.
Use ``--version-num`` on both commands for a different prediction version.

What changes
------------

* Only the third coordinates in ``merged_keypoints_raw`` and
  ``merged_keypoints_smooth`` change. Both use positive optical depth in mm
  away from the reference camera, taken from ``common_xyz_mm``. For signed
  height above the floor, use ``floor_xyz_mm[..., 2]`` in the recovery file.
* Existing X/Y, missing values, scores, time, camera order, regions of
  interest and metadata stay intact. Camera caches remain as collected.
  Keeping X/Y can move a point's reprojected image position when Z changes.
  Use the separate recovery for a coherent new registration on all axes.
* The extra root dataset ``z_original`` has shape (frames, nodes, 2).
  Channel 0 holds the former raw Z and channel 1 holds the former smooth Z.
  A finite value marks an actual replacement. Everywhere else is NaN,
  including unchanged missing points. No missing XYZ is filled.
* The backup dataset records the policy, number of views required,
  registration, estimator and SHA-256 digests. Keep the recovery file for
  per-view flags and support. The existing confidence arrays still describe
  the original processing. Their widths and column order can depend on the
  post-processing preset.

The default ``--policy cable`` requires an eligible surface estimate and a
suspect return at tracked XY in at least one camera. A weak track, acquisition
gap or implant mask cannot trigger an edit from that view. A rejected depth
has zero weight. The old raw point must be more than 15 mm closer than the
new estimate, using the registration agreement tolerance as a conservative
threshold. A raw repair is dropped if it introduces an adjacent step larger
than both the original step and 15 mm. Recheck newly exposed boundaries
until stable. Each retained raw repair equals the recovered optical depth
at the original dataset precision.

For smoothed Z, taper the raw correction over five rows with triangular
weights (1, 2, 3, 2, 1) / 9. Stop at missing or unsupported rows. Limit the
increase to the difference from the recovered track after the short
``markovids`` Savitzky-Golay pass. Forward and reverse passes bound each
step by the larger of its original magnitude and 4 mm at 100 Hz. A node
whose raw and smooth Z were identical throughout keeps identical values.
Raw and smooth edit masks can differ. No bone fitting or imputation runs.

The default permits one contributing view. Use ``--min-views 2`` as a
sensitivity check. Weak, sustained or low cable returns can survive unchanged.
Even an unedited sample can contain a cable. Review elevated poses.
The thresholds are conservative choices for this rig, without absolute
anatomical validation.

For an explicit comparison, ``--policy supported`` exports all supported
optical depths at finite points and their short filtered values, without
the cable and step checks. It can change clear points and create abrupt
transitions. Use a separate output directory for this comparison.

Inspect and recover
-------------------

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("/analysis/session_001-candidate/merged_keypoints.h5") as f:
       for channel, key in enumerate(("merged_keypoints_raw", "merged_keypoints_smooth")):
           current = f[key][..., 2]
           saved = f["z_original"][..., channel]
           changed = np.isfinite(saved)
           original = np.where(changed, saved, current)
           print(key, changed.sum())

Check the markolab-segment merge
--------------------------------

Run the plain merger on the staged folder. Give each recording its own
folder. Keep candidates outside directories searched for original sessions.
Use a new output filename each time.

.. code-block:: sh

   markolab-segment-merge-kpms /analysis/session_001-candidate \
     --output /analysis/session_001-check.parquet

The tested version of ``markolab-segment`` (main, dbaa9e7) reads
``merged_keypoints_smooth``, ``merged_keypoints_confidence``, the clock,
ROI, TOML and reference TIFF. It uses the maximum finite camera score and
computes each height as the median background depth inside the ROI divided
by ``zscale``, minus the smoothed optical Z. This scalar floor differs
from the fitted plane in the recovery file. Keep the per-session HDF5 for
raw Z, ``z_original`` and its provenance. The merger ignores these and
``post_processing_confidence``. All recordings in one Parquet file need
the same landmark names in ``kpoints.node_mapping``.

The plain merge preserves the smoothed values after conversion.
``--kinematics`` adds measures. Both ``--denoise`` and ``--cable-repair``
apply additional pose processing and can change coordinates, missing
values and scores. Compare them in separate files.

Session identifiers depend on the resolved HDF5 path. Staged and original
paths produce different identifiers. For stable identifiers across runs,
merge from the original path before and after installing an approved
correction. Do not combine staged and original copies in a recursive scan.

Install at the same path
------------------------

Only after review, with other writers stopped, use a new backup path
outside the session. Keep backups and recovery files out of discovery globs.

.. code-block:: sh

   depth-keys apply-z /data/session_001 \
     --surface /analysis/session_001.surface.h5 \
     --in-place --backup /archive/session_001.uncorrected.h5.bak

The command builds a temporary copy, reconstructs both original arrays,
locks the install, verifies a byte-for-byte backup and atomically replaces
the HDF5 file. It refuses to overwrite backups, reuse an output directory,
or apply twice. If interrupted, verify the backup digest before use and
check for a running writer before clearing a stale ``merged_keypoints.apply-z.lock``.
To undo, restore the verified original backup at the same path while no
job is writing. Keep independent later work and the corrected file separately.
