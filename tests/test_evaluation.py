import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from wayve_scenes import evaluation


class SubmissionFIDTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name) / "target"
        self.prediction = Path(temp.name) / "prediction"
        for camera in evaluation.camera_names:
            self.write_image(self.target, "scene_001", camera)

    @staticmethod
    def write_image(root, scene, camera):
        path = root / scene / "images" / camera / "000.jpeg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 12), "white").save(path)

    def test_missing_submission_keeps_per_image_penalties_and_undefined_fid(self):
        all_scores, train, test = evaluation.evaluate_submission(
            self.prediction, self.target, use_masks=False
        )
        for scores in (all_scores, train, test):
            self.assertEqual(scores["psnr"], 0.0)
            self.assertEqual(scores["lpips"], 1.0)
            self.assertIsNone(scores["scene_001"]["fid"])
            self.assertIsNone(scores["fid"])

    def test_partial_submission_keeps_scores_for_available_camera_splits(self):
        self.write_image(self.prediction, "scene_001", "left-forward")
        scores = {"ssim": 0.5, "psnr": 20.0, "lpips": 0.2}
        with (
            patch.object(evaluation, "get_metrics", return_value=scores),
            patch.object(evaluation, "get_fid_metric", wraps=self.score_fid) as fid,
        ):
            all_scores, train, test = evaluation.evaluate_submission(
                self.prediction, self.target, use_masks=False
            )
        self.assertEqual(fid.call_count, 2)
        self.assertEqual(train["fid"], 4.0)
        self.assertEqual(all_scores["fid"], 4.0)
        self.assertIsNone(test["fid"])
        self.assertEqual(test["ssim"], 0.0)
        self.assertGreater(train["ssim"], 0.0)

    @staticmethod
    def score_fid(predictions, targets):
        if not predictions or not targets:
            raise AssertionError("Attempted FID with no image pairs")
        return 4.0

    def test_dataset_fid_is_undefined_if_a_scene_has_no_pairs(self):
        for camera in evaluation.camera_names:
            self.write_image(self.target, "scene_002", camera)
            self.write_image(self.prediction, "scene_001", camera)
        scores = {"ssim": 0.5, "psnr": 20.0, "lpips": 0.2}
        with (
            patch.object(evaluation, "get_metrics", return_value=scores),
            patch.object(evaluation, "get_fid_metric", wraps=self.score_fid),
        ):
            results = evaluation.evaluate_submission(
                self.prediction, self.target, use_masks=False
            )
        for split in results:
            self.assertEqual(split["scene_001"]["fid"], 4.0)
            self.assertIsNone(split["scene_002"]["fid"])
            self.assertIsNone(split["fid"])


if __name__ == "__main__":
    unittest.main()
