import numpy as np

from diffusion_policy.dataset.pika_pick_place_image_dataset import _resize_masked_depth, preprocess_pika_depth
from scripts_real.eval_real_pika import depth_to_tensor


def test_resize_masked_depth_ignores_invalid_fill_values():
    depth = np.asarray([[0.2, 1.0], [0.4, 1.0]], dtype=np.float32)
    valid_mask = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    resized_depth, valid_weight = _resize_masked_depth(depth, valid_mask, output_size=(1, 1))

    np.testing.assert_allclose(resized_depth, [[0.3]], atol=1e-6)
    np.testing.assert_allclose(valid_weight, [[0.5]], atol=1e-6)


def test_resize_masked_depth_keeps_fully_invalid_pixels_zero():
    depth = np.ones((2, 2), dtype=np.float32)
    valid_mask = np.zeros((2, 2), dtype=np.float32)

    resized_depth, valid_weight = _resize_masked_depth(depth, valid_mask, output_size=(1, 1))

    np.testing.assert_array_equal(resized_depth, [[0.0]])
    np.testing.assert_array_equal(valid_weight, [[0.0]])


def test_training_and_real_eval_depth_preprocessing_are_identical():
    depth_raw = np.asarray(
        [
            [200, 0, 400, 65535],
            [300, 500, 900, 100],
        ],
        dtype=np.uint16,
    )
    meta = {
        "shape": [2, 1, 2],
        "depth_scale": 0.001,
        "depth_min_m": 0.01,
        "depth_max_m": 0.8,
    }

    training = preprocess_pika_depth(
        depth_raw,
        shape=meta["shape"],
        depth_scale=meta["depth_scale"],
        depth_min_m=meta["depth_min_m"],
        depth_max_m=meta["depth_max_m"],
    )
    inference = depth_to_tensor(depth_raw, meta).numpy()

    assert training.dtype == np.float32
    assert inference.dtype == np.float32
    np.testing.assert_array_equal(inference, training)
