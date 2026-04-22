"""Validator behaviour for ContrastiveConfig.strokes / unseen_strokes.

Covers the ``list[StrokeEntry]`` schema: string shorthand, legacy
``strokes_ratio`` folding, inline/ratio conflict detection, and the
uniform-weight shortcut in ``stroke_weights``.
"""
import pytest

from src.example_contrastive.config import ContrastiveConfig, StrokeEntry

BASE_KWARGS = dict(
    num_examples=2,
    max_num_params=4,
    embedding_dim=32,
    stroke_embedder={},
    image_embedder={},
    example_learner={},
    stroke_renderer={},
    training=dict(epochs=1, batch_size=8, train_size=16, test_size=8),
    wandb=dict(project="p"),
)


def _make(**overrides) -> ContrastiveConfig:
    return ContrastiveConfig(**{**BASE_KWARGS, **overrides})


class TestStrokeSchema:
    def test_string_shorthand(self):
        cfg = _make(strokes=["a", "b"])
        assert cfg.strokes == [StrokeEntry(name="a"), StrokeEntry(name="b")]
        assert cfg.stroke_dataset_dirs == ["strokes/a", "strokes/b"]
        assert cfg.stroke_weights == []  # uniform

    def test_dict_form_with_inline_weights(self):
        cfg = _make(strokes=[{"name": "a", "weight": 3}, {"name": "b"}])
        assert cfg.stroke_weights == [0.75, 0.25]

    def test_mixed_shorthand_and_dict(self):
        cfg = _make(strokes=["a", {"name": "b", "weight": 3}])
        assert cfg.stroke_weights == [0.25, 0.75]

    def test_unseen_uses_same_schema(self):
        cfg = _make(
            strokes=["a", "b"],
            unseen_strokes=[{"name": "u", "weight": 2}, "v"],
        )
        assert cfg.unseen_stroke_dataset_dirs == ["strokes/u", "strokes/v"]
        assert cfg.unseen_stroke_weights == [2 / 3, 1 / 3]


class TestLegacyRatioCompat:
    def test_strokes_ratio_folded_into_weights(self):
        cfg = _make(strokes=["a", "b", "c"], strokes_ratio=[1, 2, 1])
        assert [s.weight for s in cfg.strokes] == [1, 2, 1]
        assert cfg.stroke_weights == [0.25, 0.5, 0.25]

    def test_unseen_strokes_ratio_folded(self):
        cfg = _make(
            strokes=["a", "b"],
            unseen_strokes=["u", "v"],
            unseen_strokes_ratio=[3, 1],
        )
        assert cfg.unseen_stroke_weights == [0.75, 0.25]

    def test_ratio_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="strokes_ratio has 2 entries"):
            _make(strokes=["a", "b", "c"], strokes_ratio=[1, 2])

    def test_inline_weight_and_ratio_conflict_raises(self):
        with pytest.raises(ValueError, match="both an inline weight"):
            _make(
                strokes=[{"name": "a", "weight": 1}, "b"],
                strokes_ratio=[2, 1],
            )


class TestWeightEdgeCases:
    def test_uniform_explicit_weights_return_empty(self):
        # All-equal weights are treated as uniform (empty list) so downstream
        # ContrastiveDataset skips the WeightedRandomSampler path.
        cfg = _make(strokes=[{"name": "a", "weight": 2}, {"name": "b", "weight": 2}])
        assert cfg.stroke_weights == []

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError):
            _make(strokes=[{"name": "a", "weight": -1}])

    def test_zero_sum_weights_rejected(self):
        with pytest.raises(ValueError, match="must not sum to zero"):
            _make(strokes=[{"name": "a", "weight": 0}, {"name": "b", "weight": 0}])

    def test_empty_strokes_rejected(self):
        with pytest.raises(ValueError, match="At least one entry"):
            _make(strokes=[])


class TestReconOnly:
    def test_default_is_false(self):
        cfg = _make(strokes=["a", "b"])
        assert cfg.stroke_is_contrastive == [True, True]

    def test_recon_only_excluded_from_contrastive(self):
        cfg = _make(
            strokes=[
                "a",
                {"name": "b", "recon_only": True},
                "c",
            ],
        )
        assert cfg.stroke_is_contrastive == [True, False, True]

    def test_fewer_than_two_contrastive_strokes_rejected(self):
        # Only one stroke remains after masking recon_only — contrastive
        # loss would be degenerate, so config construction fails.
        with pytest.raises(ValueError, match="at least 2 contrastive sources"):
            _make(
                strokes=["a", {"name": "b", "recon_only": True}],
                lambda_contrastive=1.0,
            )

    def test_lambda_contrastive_zero_allows_any_count(self):
        # Pure-reconstruction runs (lambda_contrastive=0) should not trip the
        # >= 2 contrastive-stroke check.
        cfg = _make(
            strokes=[{"name": "a", "recon_only": True}, "b"],
            lambda_contrastive=0.0,
        )
        assert sum(cfg.stroke_is_contrastive) == 1
