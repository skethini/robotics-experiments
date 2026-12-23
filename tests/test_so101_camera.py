"""Tests for the cropped main camera and the wrist camera. No camera needed."""
import re
import unittest
from pathlib import Path

import numpy as np
from lerobot.cameras.utils import make_cameras_from_configs

from so101_camera import CROP, FrontCropCameraConfig, WristCameraConfig, crop_front


ROOT = Path(__file__).resolve().parent.parent
# Made for the Vaseline task, whose demos were recorded uncropped. Do not add new scripts here.
VASELINE = {
    "fable_so101_client.py", "pi0_base_client.py", "record_7_more.command", "record_7_more.sh",
    "replay_demo.py", "rollout_so_far.command", "so101_sim/camera_check.py",
}
OPENS_CAMERA = re.compile(r"VideoCapture\(|OpenCVCamera(Config)?\(|robot\.cameras|\btype: opencv\b")
USES_CROP = re.compile(r"so101_camera import .*(crop_front|FrontCropCameraConfig)|type: opencv_front_crop")
PLAIN_FRONT = re.compile(r"front[\"']?\s*:\s*(OpenCVCameraConfig|\{\s*[\"']?type[\"']?\s*:\s*[\"']?opencv\b)")

ROTATES = re.compile(r"cv2\.(rotate|flip)\(|ROTATE_\d|\brotation[\"']?\s*[:=]\s*-?[1-9]")


def uncropped(text: str) -> bool:
    """Whether a script opens a camera without the shared crop for the main one."""
    return bool(PLAIN_FRONT.search(text) or (OPENS_CAMERA.search(text) and not USES_CROP.search(text)))


def new_scripts() -> dict[str, str]:
    skip = {"so101_camera", "tests", "outputs", "node_modules"}
    paths = [path for pattern in ("*.py", "*.sh", "*.command") for path in ROOT.rglob(pattern)]
    return {name: path.read_text() for path in paths
            if not skip & set(path.relative_to(ROOT).parts) and (name := str(path.relative_to(ROOT))) not in VASELINE}


class ScriptsUseTheCropTest(unittest.TestCase):
    def test_every_script_after_vaseline_uses_the_crop(self):
        bad = [name for name, text in new_scripts().items() if uncropped(text)]
        self.assertEqual(bad, [], "These open the main camera without the crop; see so101_camera/__init__.py")

    def test_no_script_after_vaseline_rotates_a_camera(self):
        bad = [name for name, text in new_scripts().items() if ROTATES.search(text)]
        self.assertEqual(bad, [], "Both cameras are mounted upright; do not rotate them")
        for name in VASELINE:
            self.assertRegex((ROOT / name).read_text(), ROTATES, name)

    def test_the_check_tells_cropped_from_uncropped(self):
        wrist = "wrist: {type: opencv, index_or_path: 0}"
        self.assertTrue(uncropped('--robot.cameras="{ front: {type: opencv, index_or_path: 1}, ' + wrist + '}"'))
        self.assertTrue(uncropped('cameras={"front": OpenCVCameraConfig(index_or_path=1)}'))
        self.assertFalse(uncropped('--robot.cameras="{front: {type: opencv_front_crop, fps: 30}, ' + wrist + '}"'))
        for name in VASELINE:
            self.assertTrue(uncropped((ROOT / name).read_text()), name)


class FrontCropTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(0).integers(
            0, 255, (CROP["capture_height"], CROP["capture_width"], 3), dtype=np.uint8)

    def test_lerobot_camera_crops_and_reports_the_cropped_size(self):
        config = FrontCropCameraConfig(fps=30)
        self.assertEqual(config.index_or_path, CROP["front_index"])
        camera = make_cameras_from_configs({"front": config})["front"]
        out = camera._postprocess_image(self.frame)
        self.assertEqual(out.shape, (config.height, config.width, 3))
        self.assertEqual((camera.capture_width, camera.capture_height), (1280, 720))
        np.testing.assert_array_equal(out, crop_front(self.frame)[..., ::-1])  # RGB

    def test_wrist_is_the_full_unrotated_frame(self):
        self.assertNotEqual(CROP["wrist_index"], CROP["front_index"])
        camera = make_cameras_from_configs({"wrist": WristCameraConfig(fps=30)})["wrist"]
        self.assertEqual(camera.index_or_path, CROP["wrist_index"])
        np.testing.assert_array_equal(camera._postprocess_image(self.frame), self.frame[..., ::-1])
        for config in (FrontCropCameraConfig, WristCameraConfig):
            with self.assertRaises(ValueError):
                config(fps=30, rotation=180)

    def test_wrong_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            crop_front(self.frame[:480])
        with self.assertRaises(ValueError):
            FrontCropCameraConfig(index_or_path=1, fps=30, width=1280, height=720)


class SceneCheckTest(unittest.TestCase):
    """The front camera must really be looking at the ramp (camera indices move on their own)."""

    def setUp(self):
        import cv2
        self.cv2 = cv2
        self.room = crop_front(cv2.imread(str(ROOT / "so101_sim/assets/ramp/plate.png"))[..., ::-1])

    def test_the_ramp_scene_matches_and_other_pictures_do_not(self):
        from so101_camera import MATCH, scene_score
        self.assertGreater(scene_score(self.room), MATCH)
        self.assertGreater(scene_score((self.room * 0.6).astype(np.uint8)), MATCH)  # dimmer room
        rng = np.random.default_rng(1)
        others = [rng.integers(0, 255, self.room.shape, dtype=np.uint8), np.full_like(self.room, 128),
                  self.room[::-1].copy(), self.room[:, ::-1].copy()]
        for name in ("mat_tile.png", "ramp_top_front.png"):
            img = self.cv2.imread(str(ROOT / "so101_sim/assets/ramp" / name))
            others.append(self.cv2.resize(img, (CROP["width"], CROP["height"]))[..., ::-1])
        for other in others:
            self.assertLess(scene_score(other), MATCH)

    def test_a_moved_camera_is_measured(self):
        from so101_camera import scene_shift
        moved = self.cv2.warpAffine(self.room, np.float32([[1, 0, 40], [0, 1, -24]]), (CROP["width"], CROP["height"]),
                                    borderMode=self.cv2.BORDER_REPLICATE)
        dx, dy = scene_shift(moved)
        self.assertAlmostEqual(dx, 40, delta=10)
        self.assertAlmostEqual(dy, -24, delta=10)
        self.assertLess(max(map(abs, scene_shift(self.room))), 5)

    def _camera(self, pictures, found):
        """A front camera whose index i shows pictures[i]; find_front_index reports `found`."""
        from unittest import mock
        import so101_camera
        camera = make_cameras_from_configs({"front": FrontCropCameraConfig(fps=30)})["front"]
        patches = [mock.patch.object(so101_camera.OpenCVCamera, "connect", lambda self, warmup=True: None),
                   mock.patch.object(so101_camera.OpenCVCamera, "disconnect", lambda self: None),
                   mock.patch.object(type(camera), "async_read", lambda self, timeout_ms=200: pictures[self.index_or_path]),
                   mock.patch.object(so101_camera, "find_front_index", lambda skip=(), backend=0: found)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return camera

    def test_connect_keeps_the_right_camera(self):
        camera = self._camera({CROP["front_index"]: self.room}, {})
        camera.connect()
        self.assertEqual(camera.index_or_path, CROP["front_index"])

    def test_connect_finds_the_ramp_when_the_index_moved(self):
        wrong, right = CROP["front_index"], CROP["front_index"] + 1
        camera = self._camera({wrong: np.full_like(self.room, 128), right: self.room}, {right: 0.8})
        camera.connect()
        self.assertEqual(camera.index_or_path, right)

    def test_connect_fails_when_no_camera_shows_the_ramp(self):
        camera = self._camera({CROP["front_index"]: np.full_like(self.room, 128)}, {5: 0.01})
        with self.assertRaises(ConnectionError):
            camera.connect()


if __name__ == "__main__":
    unittest.main()
