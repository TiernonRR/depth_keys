import json
import logging
import os
import tomllib
from glob import glob
from pathlib import Path

# DEFINE DEFAULTS HERE
DEFAULT_OUTPUT_DIRS = {
    "kpoints_2d": "_kpoints_v{version}_2d",
    "kpoints_3d": "_kpoints_v{version}_3d",
    "renders": "renders"
}


def _requested_merge_exists(
    folder, alignment_check, frame_id_qc, correct_camera_timing, conservative_cable
):
    """Check the published merge using small sidecars and HDF5 headers only."""
    import h5py

    try:
        with (folder / "merged_keypoints.toml").open("rb") as stream:
            meta = tomllib.load(stream)
        with h5py.File(folder / "merged_keypoints.h5", "r") as h:
            shape = h["merged_keypoints_smooth"].shape
            if len(shape) != 3 or not all(shape) or shape[2] != 3:
                return False
            if conservative_cable and h["merged_keypoints_conservative"].shape != shape:
                return False
            if alignment_check is None:  # Render only. Accept trigger or relaxed row labels.
                if "frame_id" in h:
                    return h["frame_id"].shape == shape[:1]
                return h["frame_id_affected"].shape == h["reference_row"].shape == shape[:1]

            with (folder / "alignment_qc.json").open(encoding="utf-8") as stream:
                report = json.load(stream)
            if report["published"] is not True or report["status"] not in ("pass", "review"):
                return False
            if alignment_check == "strict" and (report["status"] != "pass" or report["issues"]):
                return False
            if meta["registration_qc"]["status"] != report["status"]:
                return False
            timing = meta["time_alignment"]
            if report["time_alignment"] != timing or report["rows"] != shape[0]:
                return False
            if timing["rows"] != shape[0]:
                return False
            # A checked session within tolerance is complete even without an applied shift.
            if correct_camera_timing and (
                timing["requested"] is not True
                or timing["status"] not in ("within_tolerance", "applied", "declined")
            ):
                return False
            ids = timing["frame_id_qc"]
            saved_mode = h["frame_id_affected"].attrs["mode"]
            if not (ids["mode"] == report["frame_id_qc"] == saved_mode == frame_id_qc):
                return False
            if h["merged_keypoints_raw"].shape != shape:
                return False
            labels = ("device_timestamp_ref", "reference_row", "frame_id_affected", "host_clock_affected")
            for name in labels:
                if h[name].shape != shape[:1]:
                    return False
            # The reference may still have triggers even if a different camera lacked them.
            if timing["frame_id_preserved"]:
                if h["frame_id"].shape != shape[:1]:
                    return False
            elif frame_id_qc != "relaxed" or ids["status"] != "missing" or "frame_id" in h:
                return False
            if conservative_cable:
                cable = meta["conservative_cable"]
                recipe = h["merged_keypoints_conservative"].attrs["recipe"]
                return (
                    cable["output_dataset"] == "merged_keypoints_conservative"
                    and recipe == cable["recipe"] == "guard_tapered"
                    and report["conservative_cable"] == cable
                )
            return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Old, incomplete or unreadable products cannot prove the requested work ran.
        return False


def check_directory(
        source_directory,
        version_num: str = 1,
        output_dirs: dict = {},
        *,
        alignment_check="warn",
        frame_id_qc="strict",
        correct_camera_timing=False,
        conservative_cable=False,
):
    """Check whether the expected 2D, 3D, and render artifacts exist.

    Args:
        source_directory: Directory containing camera AVI files and outputs.
        version_num: Version embedded in keypoint and overlay filenames.
        output_dirs: Optional overrides for keypoint directory names.
        alignment_check: Requested merge policy, or None for render-only checks.
        frame_id_qc: Trigger policy for a checked merge.
        correct_camera_timing: Require a recorded timing correction request.
        conservative_cable: Require both trajectories and both pairs of movies.

    Returns:
        Mapping with Boolean ``2d``, ``3d``, and ``render`` completion flags.
        The 2D check accepts either ``.slp`` or ``.pkl.gz`` for each camera;
        the 3D check also requires ``merged_keypoints.h5``.
    """
    avis = glob(os.path.join(source_directory, "*.avi"))
    avis_base = [os.path.splitext(os.path.basename(_avi))[0] for _avi in avis]
    use_output_dirs = DEFAULT_OUTPUT_DIRS | output_dirs
    keypoints2d_output_path = os.path.join(source_directory, use_output_dirs["kpoints_2d"].format(version=version_num))
    keypoints3d_output_path = os.path.join(source_directory, use_output_dirs["kpoints_3d"].format(version=version_num))
    renders_output_path = os.path.join(source_directory, "renders")
    
    iscomplete = {}
    exists_2d_output = []
    for _avi in avis_base:
        output_file = os.path.join(keypoints2d_output_path, f"{_avi}.slp")
        output_file2 = os.path.join(keypoints2d_output_path, f"{_avi}.pkl.gz")
        exists_2d_output.append(os.path.exists(output_file) | os.path.exists(output_file2))

    iscomplete["2d"] = all(exists_2d_output)
     
    exists_3d_output = []
    for _avi in avis_base:
        output_file = os.path.join(keypoints3d_output_path, f"{_avi}.pkl.gz")
        exists_3d_output.append(os.path.exists(output_file))
    exists_3d_output.append(os.path.exists(os.path.join(keypoints3d_output_path, "merged_keypoints.h5")))
    
    iscomplete["3d"] = all(exists_3d_output)
    if iscomplete["3d"] and (correct_camera_timing or frame_id_qc == "relaxed" or conservative_cable):
        iscomplete["3d"] = _requested_merge_exists(
            Path(keypoints3d_output_path), alignment_check, frame_id_qc,
            correct_camera_timing, conservative_cable,
        )

    renders_files = [f"keypoints_overlay_v{version_num}.mp4", "matplotlib_render.mp4"]
    if conservative_cable:
        renders_files += [
            f"keypoints_overlay_v{version_num}_conservative.mp4",
            "matplotlib_render_conservative.mp4",
        ]
    paths = [Path(renders_output_path) / name for name in renders_files]
    iscomplete["render"] = all(
        p.is_file() and (not conservative_cable or p.stat().st_size > 0) for p in paths
    )
    return iscomplete


def process_directory(
    source_directory,
    registration_config_path,
    ci_model_path,
    centroid_model_path,
    intrinsics_path,
    transforms_path,
    skeleton_path,
    node_names,
    glob_pattern="_proc/*.avi",
    version_num=1,
    reference_camera="",
    compute_2d=True,
    compute_3d=True,
    render=True,
    force=False,
    output_dirs = {},
    alignment_check="warn",
    correct_camera_timing=False,
    conservative_cable=False,
    frame_id_qc="strict",
):
    """Run selected keypoint and visualization stages for a session directory.

    Finds camera AVI files with ``glob_pattern``, constructs a ``Trial``, and
    runs inference, 3D registration, and rendering according to the stage flags.

    Args:
        source_directory: Session directory containing the ``_proc`` folder.
        registration_config_path: TOML settings for depth conversion and registration.
        ci_model_path: Centered-instance model directory.
        centroid_model_path: Centroid model directory.
        intrinsics_path: Camera intrinsics TOML file.
        transforms_path: Optional transforms for registration.
        skeleton_path: JSON skeleton definition used by rendering.
        node_names: Ordered names of keypoints in the SLEAP predictions.
        glob_pattern: Video path pattern relative to ``source_directory``.
        version_num: Version embedded in keypoint output directory names.
        reference_camera: Reference camera identifier stored on the trial.
        compute_2d: Whether to run SLEAP inference.
        compute_3d: Whether to convert and register keypoints.
        render: Whether to create both visualization videos.
        force: Whether to regenerate existing 2D and 3D files for selected stages.
        output_dirs: Optional overrides for keypoint directory names.
        alignment_check: Multiview check policy passed to the 3D stage.
        frame_id_qc: Trigger policy, separate from camera alignment checks.
        correct_camera_timing: Align one camera to the unchanged timeline during merge.
        conservative_cable: Add the optional Helios cable trajectory.
    """
    from depth_keys.experiment.trial import Trial
    logger = logging.getLogger(__name__)

    use_output_dirs = DEFAULT_OUTPUT_DIRS | output_dirs
    
    # do we want these hardcoded?
    video_paths = sorted(glob(os.path.join(source_directory, glob_pattern)))
    keypoints2d_output_path = os.path.join(source_directory, "_proc", use_output_dirs["kpoints_2d"].format(version=version_num))
    keypoints3d_output_path = os.path.join(source_directory, "_proc", use_output_dirs["kpoints_3d"].format(version=version_num))
    renders_output_path = os.path.join(source_directory, "_proc", "renders")
    
    if len(video_paths) > 0:
        logger.info(f"Processing videos in {source_directory}: {video_paths}")

    trial = Trial(
        trial_id=os.path.abspath(source_directory),
        video_paths=video_paths,
        version_num=version_num,
        base_dir=os.path.dirname(source_directory),
        node_names=node_names,
        video_extension=".avi",
        keypoints2d_output_path=keypoints2d_output_path,
        keypoints3d_output_path=keypoints3d_output_path,
        reference_camera=reference_camera,
        intrinsics_file=intrinsics_path,
        conda_env_name=None,
        transforms_path=transforms_path,
        # registration_config_path=registration_config_path,
    )

    # process_session: 2D keypoint prediction
    if compute_2d:
        os.makedirs(keypoints2d_output_path, exist_ok=True)
        trial.predict_keypoints(
            ci_model_path=ci_model_path,
            centroid_model_path=centroid_model_path,
            force=force,
        )
    
    # post_process: 2D -> 3D conversion
    if compute_3d:
        os.makedirs(keypoints3d_output_path, exist_ok=True)
        trial.compute_3d_keypoints(
            registration_config_path=registration_config_path,
            force=force,
            alignment_check=alignment_check,
            frame_id_qc=frame_id_qc,
            correct_camera_timing=correct_camera_timing,
            conservative_cable=conservative_cable,
        )
    
    # visualize: render keypoint overlay + 3D matplotlib video
    if render:
        alt_key_path = os.path.join(keypoints3d_output_path, "merged_keypoints.h5")
        trial.visualize(
            matplot_viz=True,
            overlay_viz=True,
            output_dir=renders_output_path, # do we want custome output render dir
            skeleton_json_path=skeleton_path,
            alt_key_path=alt_key_path,
            conservative_cable=conservative_cable,
        )
