"""Unit tests for pure-logic modules: metrics, fusion, aggregation, tracking, heads, calibration."""

from __future__ import annotations

import numpy as np
import pytest

from deepfake_detector.fusion import Fuser, apply_rule
from deepfake_detector.heads import Calibrator, HeadArtifact
from deepfake_detector.vision.aggregate import aggregate
from deepfake_detector.vision.faces import Face, iou, track_faces
from ml.common import fit_head
from ml.metrics import binary_report, ece, eer


# ------------------------------------------------------------------ metrics
def test_binary_report_counts_and_rates() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.8, 0.4, 0.7])
    r = binary_report(y, p, threshold=0.5)
    assert r.confusion == [[3, 1], [1, 3]]
    assert r.accuracy == pytest.approx(0.75)
    assert r.precision == pytest.approx(0.75)
    assert r.recall == pytest.approx(0.75)
    assert r.fpr == pytest.approx(0.25)
    assert r.fnr == pytest.approx(0.25)
    assert 0.5 < r.roc_auc <= 1.0


def test_eer_perfect_and_random() -> None:
    y = np.r_[np.zeros(50), np.ones(50)]
    assert eer(y, np.r_[np.zeros(50), np.ones(50)]) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    assert 0.35 < eer(y, rng.random(100)) < 0.65


def test_ece_zero_for_perfectly_calibrated_bins() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert ece(y, np.full(10, 0.5)) == pytest.approx(0.0)
    assert ece(np.ones(10), np.full(10, 0.2)) == pytest.approx(0.8)


# ------------------------------------------------------------------ fusion
def test_noisy_or_matches_formula_and_dominates_inputs() -> None:
    pv, pa = np.array([0.1, 0.9, 0.5]), np.array([0.1, 0.1, 0.5])
    fused = apply_rule("noisy_or", pv, pa)
    np.testing.assert_allclose(fused, 1 - (1 - pv) * (1 - pa))
    assert np.all(fused >= np.maximum(pv, pa) - 1e-12)


def test_fuser_handles_missing_modalities() -> None:
    f = Fuser("noisy_or")
    assert f.fuse(None, None) == (None, None)
    p, info = f.fuse(0.8, None)
    assert p == 0.8 and info is not None and info.method == "single_modality"
    p, info = f.fuse(None, 0.3)
    assert p == 0.3 and info is not None and "audio" in info.inputs
    p, info = f.fuse(0.5, 0.5)
    assert p == pytest.approx(0.75) and info is not None and info.method == "noisy_or"


def test_logistic_rule_requires_weights() -> None:
    with pytest.raises(ValueError):
        apply_rule("logistic", np.array([0.5]), np.array([0.5]))
    out = apply_rule("logistic", np.array([0.5]), np.array([0.5]), [1.0, 1.0, 0.0])
    assert out[0] == pytest.approx(0.5)


# ------------------------------------------------------------------ aggregation
@pytest.mark.parametrize(("method", "expected"), [("mean", 2.5), ("median", 2.5), ("max", 4.0), ("top25_mean", 4.0)])
def test_aggregate(method: str, expected: float) -> None:
    assert aggregate(np.array([1.0, 2.0, 3.0, 4.0]), method) == pytest.approx(expected)


def test_aggregate_rejects_empty_and_unknown() -> None:
    with pytest.raises(ValueError):
        aggregate(np.array([]), "mean")
    with pytest.raises(ValueError):
        aggregate(np.array([1.0]), "mode")


# ------------------------------------------------------------------ tracking
def _face(x: int, y: int, s: int = 50) -> Face:
    return Face(box=(x, y, s, s), score=0.9, landmarks=np.zeros((5, 2), np.float32))


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_track_faces_separates_two_people_across_frames() -> None:
    frames = [[_face(10, 10), _face(300, 10)], [_face(14, 12), _face(304, 8)], [_face(300, 12)], [_face(18, 10)]]
    tracks = track_faces(frames)
    assert len(tracks) == 2
    assert sorted(len(t.items) for t in tracks) == [3, 3]
    for t in tracks:
        xs = [f.box[0] for _, f in t.items]
        assert max(xs) - min(xs) < 50  # never jumps between the two people


# ------------------------------------------------------------------ heads + calibration
def test_head_roundtrip_matches_training_logits(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 8)).astype(np.float32)
    y = (x[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(int)
    fitted = fit_head(x, y, C=1.0)
    cal = Calibrator.fit(fitted.logits(x), y)
    HeadArtifact.save(tmp_path, fitted.mean, fitted.scale, fitted.coef, fitted.intercept, cal, {"name": "t"})
    art = HeadArtifact.load(tmp_path)
    np.testing.assert_allclose(art.raw_logits(x), fitted.logits(x), rtol=1e-4, atol=1e-4)
    probs = art.probs(x)
    assert probs.min() >= 0 and probs.max() <= 1
    assert binary_report(y, probs).roc_auc > 0.9


def test_platt_calibration_is_monotonic_and_improves_overconfident_scores() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    raw = (y * 2 - 1) * 1.0 + rng.normal(scale=1.5, size=2000)
    overconfident = raw * 6  # pretend an uncalibrated model scaled its logits up
    cal = Calibrator.fit(overconfident, y)
    assert cal.a > 0
    before = ece(y, 1 / (1 + np.exp(-overconfident)))
    after = ece(y, cal.prob(overconfident))
    assert after < before


def test_limitations_only_name_channels_that_were_assessed() -> None:
    from deepfake_detector.media import MediaInfo
    from deepfake_detector.pipeline import Pipeline
    from deepfake_detector.schemas import AudioResult, VisualResult

    video = MediaInfo(kind="video", has_audio=False)
    no_face = VisualResult(status="skipped", reason="No face detected")
    no_track = AudioResult(status="skipped", reason="The video has no audio track.")
    nothing = Pipeline._limitations(video, no_face, no_track)
    assert not any(line.startswith("Only the") for line in nothing)

    face = VisualResult(status="analyzed", p_fake=0.2, frames_sampled=32, frames_with_face=32)
    assert any(line.startswith("Only the face was assessed") for line in Pipeline._limitations(video, face, no_track))

    voice = AudioResult(status="analyzed", p_fake=0.2, speech_s=10.0)
    assert any(line.startswith("Only the voice was assessed") for line in Pipeline._limitations(video, no_face, voice))


def test_brief_false_detections_do_not_count_as_extra_faces() -> None:
    from deepfake_detector.media import MediaInfo
    from deepfake_detector.pipeline import Pipeline
    from deepfake_detector.schemas import TrackSummary, VisualResult

    video = MediaInfo(kind="video", has_audio=False)
    presenter = TrackSummary(track_id=0, frames=32, p_fake=0.07, logit_std=0.97)
    hand = TrackSummary(track_id=1, frames=2, p_fake=0.92, logit_std=0.18, used=False)
    vis = VisualResult(status="analyzed", p_fake=0.07, frames_sampled=32, frames_with_face=32,
                       tracks=[presenter, hand])
    assert not any("Several faces" in line for line in Pipeline._limitations(video, vis, None))

    hand.used = True
    assert any("Several faces" in line for line in Pipeline._limitations(video, vis, None))
