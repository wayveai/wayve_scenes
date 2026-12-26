import tempfile
import unittest
from pathlib import Path

import pycolmap
import torch

from wayve_scenes.utils.colmap_points import get_points_camera_from_colmap_image


class ColmapCameraPointsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        model = Path(temp.name)
        (model / "cameras.txt").write_text("1 PINHOLE 640 480 500 500 320 240\n")
        (model / "images.txt").write_text(
            "1 0.7071067811865476 0 0 0.7071067811865476 10 20 30 1 001.jpg\n"
            "10 10 1 20 20 2 30 30 3 40 40 -1\n"
            "2 1 0 0 0 0 0 0 1 002.jpg\n10 10 1 20 20 2\n"
            "3 1 0 0 0 0 0 0 1 003.jpg\n10 10 1 20 20 2\n"
            "4 1 0 0 0 0 0 0 1 004.jpg\n40 40 -1\n"
        )
        (model / "points3D.txt").write_text(
            "1 1 2 3 255 0 0 1.0 1 0 2 0 3 0\n"
            "2 4 5 6 0 255 0 3.0 1 1 2 1 3 1\n"
            "3 7 8 9 0 0 255 0.5 1 2\n"
        )
        self.reconstruction = pycolmap.Reconstruction(model)

    def test_accepts_real_colmap_pose_and_filters_bad_tracks(self):
        image = self.reconstruction.images[1]
        result = get_points_camera_from_colmap_image(image, self.reconstruction)
        # Rotate (1, 2, 3) by 90 degrees about Z, then add (10, 20, 30).
        torch.testing.assert_close(result, torch.tensor([[[8.0, 21.0, 33.0]]]))

    def test_untriangulated_keypoints_return_an_empty_cloud(self):
        image = self.reconstruction.images[4]
        result = get_points_camera_from_colmap_image(image, self.reconstruction)
        self.assertEqual(result.shape, (1, 0, 3))
        self.assertEqual(result.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
