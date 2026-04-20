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
            strokes=["a"],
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
            strokes=["a"],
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
        with pytest.raises(ValueError, match="At least one stroke"):
            _make(strokes=[])
