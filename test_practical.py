"""Run python -m unittest -v test_practical with NumPy and scikit-learn.
Small controlled features exercise the evaluation logic without MVTec files.
"""
from contextlib import chdir, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np

from practical import main, score


class EvaluationTests(unittest.TestCase):
    def test_nearest_reference_is_selected_per_location(self):
        # Each reference matches only half the cells. Together they cover all.
        image = np.ones((1, 4, 2))
        ref = np.ones((2, 4, 2))
        ref[0, :2] = 0
        ref[1, 2:] = 0
        np.testing.assert_allclose(score(image, ref), [0])

    def test_only_three_largest_distances_count(self):
        ref = np.ones((1, 5, 2))
        images = np.ones((2, 5, 2))
        images[1, :, :] = np.array([.5, 0, .75, .25, 1])[:, None]
        np.testing.assert_allclose(score(images, ref), [0, .75])

    def test_invalid_features_stop_before_model_export(self):
        with TemporaryDirectory() as folder, chdir(folder):
            for key, bad in [('reference', np.ones((168, 4, 2))),
                             ('calibration', np.full((40, 4, 2), np.nan)),
                             ('test', np.ones((83, 4, 3)))]:
                with self.subTest(split=key):
                    arrays = dict(reference=np.ones((169, 4, 2)),
                                  calibration=np.ones((40, 4, 2)), test=np.ones((83, 4, 2)))
                    arrays[key] = bad
                    np.savez('bad.npz', **arrays)
                    with self.assertRaisesRegex(ValueError, f'Invalid {key} feature array'):
                        main('bad.npz')
                    self.assertFalse(Path('mvtec_model.npz').exists())

    def test_calibration_is_independent_of_test_features(self):
        names = [f"test/good/{i}.png" for i in range(20)]
        names += [f"test/broken_small/{i}.png" for i in range(63)]
        ref = np.ones((169, 4, 2))
        calibration = np.ones((40, 4, 2))
        calibration[-2] = .75
        calibration[-1] = .5
        test = np.full((83, 4, 2), .75)
        with TemporaryDirectory() as folder, chdir(folder), redirect_stdout(StringIO()):
            for value in [0., .5]:
                test[20:] = value
                np.savez("input.npz", reference=ref, calibration=calibration,
                         test=test, names=names)
                main("input.npz")
                with np.load("mvtec_model.npz", allow_pickle=False) as output:
                    self.assertEqual(output["threshold"].item(), .25)
                    np.testing.assert_array_equal(output["truth"], np.arange(83) >= 20)
                    np.testing.assert_allclose(output["scores"][:20], .25)
                    np.testing.assert_allclose(output["scores"][20:], 1 - value)


if __name__ == "__main__":
    unittest.main()

