Recover surface height
======================

Use ``depth-keys recover-z`` to compare a cable-aware surface estimate with
the existing 3-D stage. It uses the saved 2-D predictions. It never runs a
model, changes the session, or reuses a 3-D cache. The result is a separate
HDF5 file for analysis. Keep ``compute-keypoints`` for the original workflow,
including rendering and Slurm completion checks.
After testing on a complete recording, :doc:`apply-z` can transfer Z
repairs to the existing merged file format.

Inputs
------

* One animal in one to three hardware-synchronized Helios cameras, each with
  a 640 x 480, 100 Hz, undistorted gray FFV1 AVI in ``_proc``. Values must be
  positive millimeters above background, with zero indicating no return.
* One scored ``_proc/_kpoints_v1_2d/<camera>.slp`` per camera. Run
  ``compute-keypoints SESSION --compute-2d`` first if needed. Missing
  predictions remain missing. The reader uses the actual SLEAP frame index.
  Use ``--version-num`` for a different prediction directory.
* Original uint16 quarter-mm ``_bground/<camera>.tiff`` images, the
  ``_proc/sync_metadata.toml`` intrinsics and camera order, and
  ``_proc/timestamps.txt`` with reference seconds and acquisition IDs.
* A version of ``markovids`` containing ``markovids.pcl.surface.SurfaceRig``.
  Verify the import after installing the two packages. Supply a checked
  rigid transform TOML with one source-to-reference pair per camera,
  including the identity. The example average matrices are unsuitable.
  See ``python -m markovids.pcl.fit_surface_rig --help`` for target fitting.

Run a short comparison
----------------------

.. code-block:: sh

   depth-keys recover-z /data/session_001 \
     --transform-path /calibration/checked.toml \
     --output /analysis/session_001_static.h5 --start 0 --count 1200

The output must be a new file outside the session. Omit ``--start`` and
``--count`` for a whole recording. Ranges use zero-based AVI rows. Each
range is processed independently, so its first and last two rows are missing.
Likewise a jump in acquisition ID or time invalidates every five-frame
window spanning the jump. The command rejects mismatched camera clocks,
unexpected presentation timestamps and multiple animals. By default FFV1
uses two decoder threads per camera. Set ``--decode-threads 1`` to reduce
the number of worker threads on a shared node.

The first SLEAP skeleton defines node order unless ``--node-path`` selects
an ordered subset from a ``nodes`` TOML array. All matching is by name.
The cable preset omits the snout. Mark permanently hidden features with
``--implant-mask intervals.csv``. Use the full camera name or ``*`` for all
views, a selected node, and an inclusive start and exclusive stop in the
original recording. The mask excludes marked samples from neighboring fits.

.. code-block:: text

   camera,node,start,stop
   *,back_top,100,180

How the estimate works
----------------------

A 3 x 3 median preserves clear samples, including short peaks. A missing
median or a return at least 65 mm high in the central 7 x 7 pixels triggers
a check for a wide, high plateau. On a suspect patch the algorithm masks
the bright ridge and its fringe, fits a robust quadratic to visible flanks
in a 29 x 29 neighborhood, then takes a centered five-frame median along
the track. ``--method median`` replaces the quadratic with a flank median.
Only suspect centers receive temporal filtering. The thresholds and pixel
sizes are specific to this setup.

Start with ``--registration static``. For comparison, write a different
file with ``--registration planar`` for a floor-tangent torso correction.
It preserves floor height for unchanged contributors. A change in pairwise
agreement can still remove or restore a point. ``--registration bounded``
also allows vertical shifts. Suspects and flagged points cannot move cameras.
The correction needs at least three reliable matching torso landmarks.

Reading the result
------------------

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("/analysis/session_001_static.h5", "r") as f:
       if not f.attrs.get("complete"):
           raise ValueError("Incomplete file")
       node = list(f["node_names"].asstr()[:]).index("back_middle_lower")
       status = f["status"][:, node]
       z = f["floor_xyz_mm"][:, node, 2]
       two_or_more = np.isin(status, [2, 3])
       print("Multi-view fraction", two_or_more.mean())
       z_multi = np.where(two_or_more, z, np.nan)

V, T and K mean camera, synchronized time and landmark in ``cameras``,
``frame`` and ``node_names`` order. ``frame_id`` is V x T and ``time_s`` is
the reference clock. Read ``complete`` before consuming an output.

* ``xy_height_score`` is V x T x K x 4 with pixel XY, local mm height and
  the original score. ``review_bits`` and ``suspect`` are V x T x K.
  Flagged estimates are excluded even when finite. ``camera_xyz_mm`` is
  V x T x K x 3 in each camera's optical frame.
* ``status`` is T x K. Zero means missing, 1–3 count accepted views and
  4 means two eligible views disagreed by more than 15 mm. Status 0 or 4
  gives NaNs and zero weights. ``weight`` is V x T x K. ``max_pair_mm``
  is T x K and is NaN if fewer than two views were eligible.
* ``common_xyz_mm`` (also ``merged_keypoints_raw``) is T x K x 3 in reference
  optical coordinates, with positive Z away from the camera.
  ``floor_xyz_mm`` has the same shape with right, up and toward-camera axes.
  Height zero is the fitted reference floor. ``local_height_mm`` is the
  weighted mean of accepted local background differences.
* ``frame_offset_mm`` is V x T x 3, subtracted in reference coordinates.
  ``offset_support`` counts the anchors. The file stores the rigid
  transforms, reference basis, plane distance and input metadata hashes.
  There is no smoothing or gap filling.

The review bit values are additive. They mark weak XY (1), sparse fit (2),
persistent coverage or inadequate support (4), time gap or edge (8), affected
thin or head feature (16), instability (32), implant (64) and ambiguous
elevation (128). Low cables, raised head poses, tail edges and continuous
occlusion remain difficult. This estimates a visible surface. Validate with
a known-height target before absolute measurements, and report coverage by
landmark and posture along with error.
