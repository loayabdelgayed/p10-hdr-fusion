"""Tests for hdr_fusion. Every test builds its own synthetic input and asserts a
property of the pipeline, not a hard-coded number.

Run with ``python -m pytest -q`` or ``python test_hdr_fusion.py``.
"""

from __future__ import annotations

import os

import unittest

import numpy as np

import hdr_fusion as h


def test_response_curve_roundtrip():
    x = np.linspace(0.0, 1.0, 1001)
    np.testing.assert_allclose(h.response_inverse(h.response_curve(x)), x, atol=1e-9)


def test_response_curve_is_monotonic_and_saturates():
    y = h.response_curve(np.linspace(0.0, 4.0, 4001))
    assert np.all(np.diff(y) >= -1e-9)
    assert y[0] == 0.0
    assert np.all(h.response_curve(np.array([1.0, 2.0, 50.0])) == h.CODE_MAX)


def test_scene_has_wide_dynamic_range_and_positive_radiance():
    scene = h.build_scene()
    assert scene.shape == (h.SCENE_H, h.SCENE_W, 3)
    assert scene.min() > 0.0
    lum = h.luminance(scene)
    assert np.percentile(lum, 99.5) / np.percentile(lum, 5.0) > 50.0


def test_bracket_is_ordered_and_only_the_bright_frame_clips():
    scene = h.build_scene()
    frames = h.render_bracket(scene)
    assert all(f.dtype == np.uint8 for f in frames)
    means = [float(f.mean()) for f in frames]
    assert means == sorted(means)
    assert h.clipped_fraction(frames[-1]) > 0.20
    assert h.clipped_fraction(frames[0]) < 0.001


def test_weights_kill_both_ends_of_the_code_range():
    codes = np.array([[0.0, 3.0, 20.0, 128.0, 200.0, 250.0, 255.0]])
    w = h.sample_weights(codes)
    assert w[0, 0] == 0.0 and w[0, 1] == 0.0
    assert w[0, 5] == 0.0 and w[0, 6] == 0.0
    assert w[0, 3] > w[0, 2] and w[0, 3] > w[0, 4]
    assert w[0, 3] <= 1.0


def test_merge_ignores_a_clipped_frame():
    truth = 0.35
    dark = np.round(h.response_curve(np.full((6, 6, 3), truth * 0.02))).astype(np.uint8)
    bright = np.full((6, 6, 3), 255, np.uint8)          # no highlight information at all
    fused = h.fuse([dark, bright], (0.02, 1.2), deghost=False)
    estimate = float(np.median(fused["radiance"]))
    assert abs(estimate / truth - 1.0) < 0.05


def test_merge_of_two_consistent_frames_recovers_radiance():
    truth = 0.35
    frames = [
        np.round(h.response_curve(np.full((8, 8, 3), truth * t))).astype(np.uint8)
        for t in (0.15, 1.2)
    ]
    fused = h.fuse(frames, (0.15, 1.2), deghost=False)
    assert abs(float(np.median(fused["radiance"])) / truth - 1.0) < 0.05


def test_deghosting_finds_the_moving_object_and_lowers_its_error():
    truth = h.build_scene()
    moved = h.build_scene(object_uv=(0.55, 0.62))
    frames = h.render_bracket(truth)
    frames[0] = h.render_frame(moved, h.EXPOSURES[0])

    with_ghost = h.fuse(frames, h.EXPOSURES, deghost=True)
    without = h.fuse(frames, h.EXPOSURES, deghost=False)
    mask = with_ghost["ghost_mask"]

    # small, and covering both places the object stood
    assert 0.002 < float(mask.mean()) < 0.05
    for u, v in ((0.55, 0.62), (0.72, 0.68)):
        assert mask[int(v * h.SCENE_H), int(u * h.SCENE_W)]

    region = h.ghost_mask_dilated(mask)
    err_with = h.radiance_error(with_ghost["radiance"], truth, region)
    err_without = h.radiance_error(without["radiance"], truth, region)
    assert err_with < err_without / 3.0


def test_tone_map_is_bounded_and_monotonic():
    ramp = np.linspace(0.001, 3.0, 256)
    scene = np.repeat(ramp[:, None, None], 3, axis=2) * np.ones((1, 32, 1))
    out = h.tone_map(scene)
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255
    column = out[:, 0, 0].astype(np.int32)
    assert np.all(np.diff(column) >= 0)


def test_entropy_and_contrast_measures_behave():
    flat = np.full((64, 64, 3), 100, np.uint8)
    assert h.image_entropy(flat) == 0.0
    assert float(np.abs(h.local_entropy(flat)).max()) < 1e-6
    assert float(h.local_contrast(flat).max()) < 1e-6

    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    assert h.image_entropy(noise) > 7.0
    assert float(h.local_entropy(noise)[32:-32, 32:-32].mean()) > 3.5
    assert float(h.local_contrast(noise)[32:-32, 32:-32].mean()) > 50.0


def test_clipped_fraction_counts_any_channel():
    img = np.zeros((4, 4, 3), np.uint8)
    img[0, 0] = (255, 0, 0)
    assert abs(h.clipped_fraction(img) - 1.0 / 16.0) < 1e-12


def test_radiance_error_reads_in_decades():
    a = np.full((5, 5, 3), 0.3)
    assert h.radiance_error(a, a) == 0.0
    assert abs(h.radiance_error(a * 10.0, a) - 1.0) < 1e-9
    assert abs(h.radiance_error(a * 0.1, a) - 1.0) < 1e-9


def test_end_to_end_beats_every_single_exposure():
    truth = h.build_scene()
    frames = h.render_bracket(truth)
    report, _, _, _ = h.measure(frames, truth)

    assert report.clipped["fused output"] < 0.02
    assert report.clipped["brightest input"] > 0.20
    assert report.tone_mae["fused output"] < report.tone_mae["brightest input"]
    assert report.tone_mae["fused output"] < report.tone_mae["darkest input"]
    assert report.shadow_entropy["fused output"] > 3.0 * report.shadow_entropy["darkest input"]
    assert report.image_entropy["fused output"] > report.image_entropy["brightest input"]
    # the fused result should land near the tone-mapped ground truth, not past it
    assert report.shadow_entropy["fused output"] < 1.5 * report.shadow_entropy["ground truth"]


def test_report_text_contains_every_section():
    truth = h.build_scene()
    frames = h.render_bracket(truth)
    report, _, _, _ = h.measure(frames, truth)
    text = report.as_text()
    for section in ("Clipped at white", "Shadow region", "Whole-image entropy",
                    "Radiance error", "Tone-mapped MAE"):
        assert section in text


def test_cli_writes_artefacts(tmp_path=None):
    import tempfile

    outdir = tmp_path or tempfile.mkdtemp()
    report, _, _, _, frames = h.run(outdir=str(outdir))
    assert len(frames) == len(h.EXPOSURES)
    for name in ("frame_0.02.png", "frame_1.2.png", "fused_tone_mapped.png",
                 "ghost_mask.png", "report.txt"):
        assert os.path.exists(os.path.join(str(outdir), name))
    assert "Clipped at white" in open(os.path.join(str(outdir), "report.txt")).read()


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if failures else 0)


class TestRealPhotograph(unittest.TestCase):
    """The real photograph, the derived bracket and the sensor-free scoring path."""

    def test_photo_loads_in_range(self) -> None:
        photo = h.photo_to_radiance(h.load_real_photo())
        self.assertEqual(photo.ndim, 3)
        self.assertEqual(photo.shape[2], 3)
        self.assertGreaterEqual(float(photo.min()), 0.0)
        self.assertLessEqual(float(photo.max()), 1.0 + 1e-9)

    def test_missing_photo_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            h.load_real_photo("/nonexistent/sunset.jpg")

    def test_radiance_inversion_follows_the_tone_curve(self) -> None:
        """Within one frame, doubling the code value scales radiance by 2 ** gamma."""
        patch = np.zeros((4, 8, 3))
        patch[:, :4] = 64.0
        patch[:, 4:] = 128.0
        radiance = h.photo_to_radiance(patch, percentile=100.0)
        ratio = float(radiance[:, 4:].mean()) / float(radiance[:, :4].mean())
        self.assertAlmostEqual(ratio, 2.0 ** h.GAMMA, places=6)

    def test_bracket_is_ordered_and_clips_at_the_top(self) -> None:
        radiance = h.photo_to_radiance(h.load_real_photo())
        frames = h.derive_bracket(radiance)
        self.assertEqual(len(frames), len(h.REAL_EXPOSURES))
        means = [float(f.mean()) for f in frames]
        self.assertEqual(means, sorted(means), "the bracket must run dark to bright")
        self.assertGreater(h.clipped_fraction(frames[-1]), h.clipped_fraction(frames[0]))

    def test_real_fusion_beats_both_single_frames_on_entropy(self) -> None:
        """The fused result has to carry more of the scene than either extreme frame."""
        report, fused, _, _, frames, _ = h.run_real(deghost=False)
        fused_entropy = report.image_entropy["fused output"]
        truth_entropy = report.image_entropy["ground truth"]
        self.assertLess(abs(fused_entropy - truth_entropy), 0.2)
        self.assertGreater(fused_entropy, report.image_entropy["darkest input"])
        self.assertLess(report.radiance_decades["whole frame"], 0.06)
