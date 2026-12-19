Process a session
=================

The command takes a **session directory** containing a ``_proc`` subdirectory.
It looks for camera AVI files directly inside ``_proc``::

   session_001/
     _proc/
       camera_A.avi
       camera_B.avi

If your recordings start as ``.dat`` files, convert them with
``markolab-cli convert-dat-to-avi PATH_TO_DAT_FILE`` and place the resulting
camera AVIs in this layout. Keep the source recordings until you have checked
the converted videos.

Copy and edit the example config files for your cameras and models, then set
their paths in your shell::

   export DEPTHKEYS_CONFIG="/path/to/my_config.toml"
   export DEPTHKEYS_NODES="/path/to/my_nodes.toml"
   export DEPTHKEYS_SKELETON="/path/to/my_skeleton.json"
   # Optional for three cameras
   # export DEPTHKEYS_TRANSFORM="/path/to/my_transforms.toml"
   export DEPTHKEYS_INTRINSICS="/path/to/intrinsics.toml"
   export DEPTHKEYS_CENTROID_MODEL="/path/to/centroid_model"
   export DEPTHKEYS_CI_MODEL="/path/to/centered_instance_model"
   export DEPTHKEYS_REFERENCE_CAMERA="camera_A"

Run the stages in order. Use a GPU node for the first command::

   depth-keys compute-keypoints /path/to/session_001 --compute-2d
   depth-keys compute-keypoints /path/to/session_001 --compute-3d
   depth-keys compute-keypoints /path/to/session_001 --render

You can select all stages in one run on a GPU node::

   depth-keys compute-keypoints /path/to/session_001 --compute-2d --compute-3d --render

If your data includes a cable, for example in experiments with fiber
photometry, use ``example_configs/default_cable/config_cable.toml`` and its
accompanying ``nodes.toml`` and ``skeleton.json``. We suggest skipping
``snout`` in your predictions. For example, set the paths before running the
same processing commands::

   export DEPTHKEYS_CONFIG="/path/to/example_configs/default_cable/config_cable.toml"
   export DEPTHKEYS_NODES="/path/to/example_configs/default_cable/nodes.toml"
   export DEPTHKEYS_SKELETON="/path/to/example_configs/default_cable/skeleton.json"

The config supplies the recording's depth filters and post-processing stages.
Explicit CLI path options override the corresponding environment variables.
Select at least one processing stage.

Three-camera registration
-------------------------

Use a standalone rigid transform TOML to try a stored calibration first::

   depth-keys compute-keypoints /path/to/session_001 --compute-3d \
      --transform-path /path/to/my_transforms.toml --alignment-check strict

The default ``warn`` policy and ``strict`` both check a supplied registration
after any requested timing correction. An unusable transform or failed
spatial check triggers a single new fit on the same paired data. Clock
warnings alone do not trigger a spatial refit. Use ``strict`` to keep the
previous merge if the checks still fail. With no transform path the
pipeline fits the session directly. The ``off`` policy disables these checks.

Read ``registration_qc.transform_source``, ``registration_qc.refit_attempted``
and any ``registration_qc.supplied_issues`` in ``merged_keypoints.toml``.
For an unsuccessful run check the latest ``alignment_qc.json``.

Output files
------------

Outputs are written beside the AVIs::

   session_001/_proc/_kpoints_v1_2d/     # per-camera .slp predictions and arrays
   session_001/_proc/_kpoints_v1_3d/     # per-camera 3D files and merged_keypoints.h5
   session_001/_proc/renders/            # matplotlib_render.mp4 and keypoints_overlay_v1.mp4

Existing 2D and per-camera 3D files are reused. Add ``--force`` when you need
to regenerate the selected stage's files, for example after changing a model
or config. Rendering reads ``merged_keypoints.h5`` and its companion
``merged_keypoints.toml`` from the 3D output directory. The 3D stage with
``--force`` also rebuilds derived 2D caches from the SLP files. The 3D
and rendering stages open source AVIs for reading and write separate outputs.
