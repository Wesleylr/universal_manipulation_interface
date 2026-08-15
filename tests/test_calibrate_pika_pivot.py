import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts_real.calibrate_pika_pivot import fit_pivot


class CalibratePikaPivotTest(unittest.TestCase):
    def test_recovers_sensor_to_pivot_offset(self):
        rotations = Rotation.from_euler(
            "xyz",
            [
                [0.0, 0.0, 0.0],
                [0.3, -0.2, 0.1],
                [-0.4, 0.1, 0.5],
                [0.2, 0.6, -0.3],
                [-0.5, -0.4, 0.2],
            ],
        ).as_matrix()
        expected_offset = np.asarray([0.015, -0.025, 0.120])
        expected_pivot = np.asarray([-0.10, 0.22, 0.13])
        translations = expected_pivot - np.einsum("nij,j->ni", rotations, expected_offset)

        fit = fit_pivot(rotations, translations)

        np.testing.assert_allclose(fit.pika_to_pivot, expected_offset, atol=1e-10)
        np.testing.assert_allclose(fit.pivot_in_locator, expected_pivot, atol=1e-10)
        np.testing.assert_allclose(fit.residual_vectors, 0.0, atol=1e-10)
        self.assertEqual(fit.rank, 6)


if __name__ == "__main__":
    unittest.main()
