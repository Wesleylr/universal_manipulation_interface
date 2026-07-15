import numpy as np

from diffusion_policy.dataset.pika_pick_place_image_dataset import _resize_masked_depth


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
