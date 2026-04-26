import logging
from pathlib import Path

import numpy as np
import pytest
import torch

import src.strokes_v2.strokes  # noqa: F401
from src.strokes_v2.stroke_dataset import StrokeDataset, StrokeDatasetConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
#
# Under the example-sharded layout every shard holds exactly ``shard_size``
# examples in variant-major order.  Alignment validator requires
# ``shard_size`` to be a multiple of ``examples_per_variant`` (S >= E) or
# vice-versa (S < E), so fixtures pick sizes that satisfy one of these.

def make_config(**kwargs) -> StrokeDatasetConfig:
    defaults = dict(
        name="circle",
        length=24,
        min_examples_per_variant=4,  # ignored for single-variant
        seed=0,
        image_size=32,
        shard_size=12,
    )
    return StrokeDatasetConfig(**{**defaults, **kwargs})


def make_config_fixed(**kwargs) -> StrokeDatasetConfig:
    # length=24, min_epv=4 → V=6, E=4; shard_size=12 → 2 shards, each
    # containing 3 variants (12 examples) in variant-major order.
    defaults = dict(
        name="circle+fixed(radius)",
        length=24,
        min_examples_per_variant=4,
        seed=0,
        image_size=32,
        shard_size=12,
    )
    return StrokeDatasetConfig(**{**defaults, **kwargs})


@pytest.fixture
def dataset_dir(tmp_path) -> Path:
    """Single-variant dataset (circle, no fixed stage)."""
    config = make_config()
    StrokeDataset.generate_and_save(config, tmp_path, logger)
    return tmp_path


@pytest.fixture
def fixed_dataset_dir(tmp_path) -> Path:
    """Multi-variant dataset (circle+fixed(radius))."""
    config = make_config_fixed()
    StrokeDataset.generate_and_save(config, tmp_path, logger)
    return tmp_path


# ---------------------------------------------------------------------------
# StrokeDatasetConfig — single-variant
# ---------------------------------------------------------------------------

def test_config_single_variant_no_fixed():
    cfg = make_config()
    assert cfg.num_variants == 1
    assert cfg.examples_per_variant == 24  # equals length


def test_config_single_variant_exact_fixed():
    # All fixed slots have exact values → single-variant
    cfg = StrokeDatasetConfig(
        name="circle+fixed(radius=0.5)",
        length=100,
        min_examples_per_variant=10,  # ignored for single-variant
        seed=0, image_size=32, shard_size=50,
    )
    assert cfg.num_variants == 1
    assert cfg.examples_per_variant == 100


# ---------------------------------------------------------------------------
# StrokeDatasetConfig — multi-variant (infinite)
# ---------------------------------------------------------------------------

def test_config_multi_variant_num_variants():
    cfg = make_config_fixed()  # length=24, min_epv=4 → 6 variants
    assert cfg.num_variants == 6
    assert cfg.examples_per_variant == 4


def test_config_num_shards_S_ge_E():
    # S=12, E=4 → 2 shards
    assert make_config_fixed(length=24, shard_size=12).num_shards == 2


def test_config_num_shards_S_lt_E():
    # S=2, E=4 → 12 shards (each holds half a variant)
    assert make_config_fixed(length=24, shard_size=2).num_shards == 12


def test_config_length_not_divisible_by_min_epv_raises():
    with pytest.raises(ValueError, match="min_examples_per_variant"):
        make_config_fixed(length=25, min_examples_per_variant=4, shard_size=5)


def test_config_length_not_divisible_by_shard_size_raises():
    with pytest.raises(ValueError, match="shard_size"):
        make_config_fixed(length=24, shard_size=7)


def test_config_shard_alignment_S_ge_E_raises():
    # S=6, E=4 → S >= E but 6 % 4 != 0 → fails alignment validator
    with pytest.raises(ValueError, match="shard_size"):
        make_config_fixed(length=24, min_examples_per_variant=4, shard_size=6)


def test_config_shard_alignment_S_lt_E_raises():
    # S=3, E=4 → S < E but 4 % 3 != 0 → fails alignment validator
    with pytest.raises(ValueError, match="examples_per_variant"):
        make_config_fixed(length=24, min_examples_per_variant=4, shard_size=3)


def test_config_num_augments_no_fixed():
    assert make_config(name="circle").num_augments == 0


def test_config_num_augments_with_fixed():
    assert make_config_fixed().num_augments == 1


def test_config_save_load_roundtrip(tmp_path):
    config = make_config_fixed()
    path = tmp_path / "config.yaml"
    config.save(path)
    loaded = StrokeDatasetConfig.load(path)
    assert loaded == config


# ---------------------------------------------------------------------------
# generate_and_save — directory structure
# ---------------------------------------------------------------------------

def test_generate_creates_config_yaml(fixed_dataset_dir):
    assert (fixed_dataset_dir / "config.yaml").exists()


def test_generate_creates_shard_dirs(fixed_dataset_dir):
    assert (fixed_dataset_dir / "shard_0000").exists()
    assert (fixed_dataset_dir / "shard_0001").exists()


def test_generate_creates_params_and_images(fixed_dataset_dir):
    for shard in ["shard_0000", "shard_0001"]:
        assert (fixed_dataset_dir / shard / "params.pt").exists()
        assert (fixed_dataset_dir / shard / "images.npz").exists()


def test_generate_creates_variants_txt(fixed_dataset_dir):
    for shard in ["shard_0000", "shard_0001"]:
        assert (fixed_dataset_dir / shard / "variants.txt").exists()


def test_variants_txt_contains_fully_resolved_labels(fixed_dataset_dir):
    # shard_0000 holds variants 0,1,2 of circle+fixed(radius); each line is a
    # pipeline-spec-style label with a concrete float for `radius`.
    lines = (fixed_dataset_dir / "shard_0000" / "variants.txt").read_text().strip().split("\n")
    assert len(lines) == 3
    for line in lines:
        assert line.startswith("circle+fixed(radius=")
        assert line.endswith(")")


def test_variants_txt_single_variant_no_fixed(dataset_dir):
    # Plain `circle`, no fixed stage → one line equal to the stroke name.
    lines = (dataset_dir / "shard_0000" / "variants.txt").read_text().strip().split("\n")
    assert lines == ["circle"]


# ---------------------------------------------------------------------------
# generate_and_save — on-disk tensor shapes
# ---------------------------------------------------------------------------

def test_params_shape_no_fixed(dataset_dir):
    # Single-variant, shard_size=12, A=0 → (12, 1, 3, 4)
    params = torch.load(dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    assert params.shape == (12, 1, 3, 4)


def test_images_shape_no_fixed(dataset_dir):
    images = np.load(dataset_dir / "shard_0000" / "images.npz")["images"]
    assert images.shape == (12, 32, 32, 4)
    assert images.dtype == np.uint8


def test_params_shape_with_fixed(fixed_dataset_dir):
    # Multi-variant, shard_size=12, A=1 → (12, 2, 3, 4)
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    assert params.shape == (12, 2, 3, 4)


def test_images_shape_with_fixed(fixed_dataset_dir):
    images = np.load(fixed_dataset_dir / "shard_0000" / "images.npz")["images"]
    assert images.shape == (12, 32, 32, 4)
    assert images.dtype == np.uint8


def test_fixed_model_params_have_null_at_fixed_slot(fixed_dataset_dir):
    # pipeline: fixed(radius) — radius is slot index 2 for circle.
    # params shape (S, 1+A, P, 4); model params at index -1.
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    model_params = params[:, -1, :, :]  # (S, P, 4)
    assert torch.all(model_params[:, 2, 0] == 0.0)


def test_original_params_not_null_at_fixed_slot(fixed_dataset_dir):
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, 0, :, :]  # (S, P, 4)
    assert torch.all(orig_params[:, 2, 0] == 3.0)  # Length type label


def test_fixed_value_constant_within_variant(fixed_dataset_dir):
    # Variant-major: shard 0 has 3 consecutive variants × 4 examples each.
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, 0, :, :]  # (12, P, 4)
    radii = orig_params[:, 2, 1].view(3, 4)  # (V_in_shard, E)
    for v in range(3):
        assert torch.allclose(radii[v], radii[v, 0].expand_as(radii[v]))


def test_fixed_value_varies_across_variants(fixed_dataset_dir):
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, 0, :, :]  # (12, P, 4)
    variant_radii = orig_params[:, 2, 1].view(3, 4)[:, 0]  # first example of each variant
    assert not torch.allclose(variant_radii, variant_radii[0].expand_as(variant_radii))


# ---------------------------------------------------------------------------
# generate_and_save — partial shard_indices
# ---------------------------------------------------------------------------

def test_partial_shard_generation(tmp_path):
    config = make_config_fixed()
    save_dir = tmp_path / "partial"
    save_dir.mkdir()
    config.save(save_dir / StrokeDataset.CONFIG_FILE)
    StrokeDataset.generate_and_save(config, save_dir, logger, shard_indices=[0])
    assert (save_dir / "shard_0000" / "params.pt").exists()
    assert not (save_dir / "shard_0001").exists()


# ---------------------------------------------------------------------------
# load_from_dir / __getitem__
# ---------------------------------------------------------------------------

def test_load_len_single_variant(dataset_dir):
    ds = StrokeDataset.load_from_dir(dataset_dir, logger, mode="images")
    assert len(ds) == 1


def test_load_len_multi_variant(fixed_dataset_dir):
    ds = StrokeDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    assert len(ds) == 6


def test_getitem_shapes_single_variant(dataset_dir):
    ds = StrokeDataset.load_from_dir(dataset_dir, logger, mode="images")
    params, images = ds[0]
    assert params.shape == (24, 3, 4)       # (E=length, P, 4)
    assert images.shape == (24, 32, 32, 4)


def test_getitem_shapes_multi_variant(fixed_dataset_dir):
    ds = StrokeDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    params, images = ds[0]
    assert params.shape == (4, 3, 4)        # (E=min_epv, P, 4)
    assert images.shape == (4, 32, 32, 4)


def test_getitem_model_params_no_fixed(dataset_dir):
    ds = StrokeDataset.load_from_dir(dataset_dir, logger, mode="images")
    params, _ = ds[0]
    assert torch.all(params[:, :, 0] != 0.0)


def test_getitem_model_params_with_fixed(fixed_dataset_dir):
    ds = StrokeDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    params, _ = ds[0]
    assert torch.all(params[:, 2, 0] == 0.0)


def test_load_max_variants(fixed_dataset_dir):
    # fixture has E=4; max_examples=16 → 4 variants
    ds = StrokeDataset.load_from_dir(fixed_dataset_dir, logger, mode="images", max_examples=16)
    assert len(ds) == 4


def test_load_max_examples_single_variant(dataset_dir):
    # single-variant fixture has E=length=24; max_examples=10 → 1 variant × 10 examples
    ds = StrokeDataset.load_from_dir(dataset_dir, logger, mode="images", max_examples=10)
    assert len(ds) == 1
    params, images = ds[0]
    assert params.shape[0] == 10
    assert images.shape[0] == 10


def test_variant_label_multi_variant(fixed_dataset_dir):
    ds = StrokeDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    for v in range(len(ds)):
        label = ds.variant_label(v)
        assert label.startswith("circle+fixed(radius=")


def test_variant_label_single_variant(dataset_dir):
    ds = StrokeDataset.load_from_dir(dataset_dir, logger, mode="images")
    assert ds.variant_label(0) == "circle"


def test_load_mode_latents_raises_without_latents(dataset_dir):
    with pytest.raises(FileNotFoundError, match="Latents file not found"):
        StrokeDataset.load_from_dir(dataset_dir, logger, mode="latents")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_same_seed_same_data(tmp_path):
    config = make_config_fixed(seed=42)
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    StrokeDataset.generate_and_save(config, dir_a, logger)
    StrokeDataset.generate_and_save(config, dir_b, logger)
    p_a = torch.load(dir_a / "shard_0000" / "params.pt", weights_only=True)
    p_b = torch.load(dir_b / "shard_0000" / "params.pt", weights_only=True)
    assert torch.allclose(p_a, p_b)


def test_different_seed_different_data(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    StrokeDataset.generate_and_save(make_config_fixed(seed=0), dir_a, logger)
    StrokeDataset.generate_and_save(make_config_fixed(seed=1), dir_b, logger)
    p_a = torch.load(dir_a / "shard_0000" / "params.pt", weights_only=True)
    p_b = torch.load(dir_b / "shard_0000" / "params.pt", weights_only=True)
    assert not torch.allclose(p_a, p_b)
