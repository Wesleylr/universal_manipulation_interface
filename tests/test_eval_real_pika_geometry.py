import numpy as np
import scipy.spatial.transform as st

from scripts_real.eval_real_pika_utils.geometry import (
    PIKA_ORIGIN_IN_RM,
    RM_TO_PIKA_ROT,
    build_pika_to_rm_transform,
    build_rm_to_pika_transform,
    transform_pose_mat,
)


def test_pika_realman_calibration_matches_pika_manip():
    np.testing.assert_array_equal(
        RM_TO_PIKA_ROT,
        np.asarray(
            [
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    expected_origin = [0.00640483, -0.01796124, 0.17187513]
    np.testing.assert_allclose(PIKA_ORIGIN_IN_RM, expected_origin)

    rm_to_pika = build_rm_to_pika_transform()
    pika_to_rm = build_pika_to_rm_transform()
    np.testing.assert_allclose(rm_to_pika @ pika_to_rm, np.eye(4), atol=1e-7)
    np.testing.assert_allclose(pika_to_rm[:3, 3], expected_origin)


def test_pika_translation_axes_map_to_calibrated_realman_tool_axes():
    pika_to_rm = build_pika_to_rm_transform()
    expected_rm_translations = {
        "x": np.asarray([0.0, 0.0, 1.0]),
        "y": np.asarray([0.0, -1.0, 0.0]),
        "z": np.asarray([1.0, 0.0, 0.0]),
    }

    for axis_idx, axis in enumerate(("x", "y", "z")):
        pika_delta = np.eye(4, dtype=np.float32)
        pika_delta[axis_idx, 3] = 1.0
        rm_delta = transform_pose_mat(pika_delta, pika_to_rm)
        np.testing.assert_allclose(
            rm_delta[:3, 3], expected_rm_translations[axis], atol=1e-7
        )


def test_pika_rotation_includes_tcp_offset_lever_arm():
    pika_delta = np.eye(4, dtype=np.float32)
    pika_delta[:3, :3] = st.Rotation.from_euler("z", 90, degrees=True).as_matrix()

    rm_delta = transform_pose_mat(pika_delta, build_pika_to_rm_transform())

    np.testing.assert_allclose(
        rm_delta[:3, :3],
        st.Rotation.from_euler("x", 90, degrees=True).as_matrix(),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        rm_delta[:3, 3], [0.0, 0.15391389, 0.18983637], atol=1e-7
    )
