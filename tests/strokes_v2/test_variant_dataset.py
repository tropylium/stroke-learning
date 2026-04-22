import logging
from pathlib import Path

import numpy as np
import pytest
import torch

import src.strokes_v2.strokes  # noqa: F401
from src.strokes_v2.variant_dataset import VariantDataset, VariantDatasetConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_config(**kwargs) -> VariantDatasetConfig:
    defaults = dict(
        pipeline_spec="circle",
        length=24,
        min_examples_per_variant=4,
        seed=0,
        image_size=32,
        shard_size=3,
    )
    return VariantDatasetConfig(**{**defaults, **kwargs})


def make_config_fixed(**kwargs) -> VariantDatasetConfig:
    defaults = dict(
        pipeline_spec="circle+fixed(radius)",
        length=24,
        min_examples_per_variant=4,
        seed=0,
        image_size=32,
        shard_size=3,
    )
    return VariantDatasetConfig(**{**defaults, **kwargs})


@pytest.fixture
def dataset_dir(tmp_path) -> Path:
    """Single-variant dataset (circle, no fixed stage)."""
    config = make_config()
    VariantDataset.generate_and_save(config, tmp_path, logger)
    return tmp_path


@pytest.fixture
def fixed_dataset_dir(tmp_path) -> Path:
    """Multi-variant dataset (circle+fixed(radius))."""
    config = make_config_fixed()
    VariantDataset.generate_and_save(config, tmp_path, logger)
    return tmp_path


# ---------------------------------------------------------------------------
# VariantDatasetConfig — single-variant
# ---------------------------------------------------------------------------

def test_config_single_variant_no_fixed():
    cfg = make_config()
    assert cfg.num_variants == 1
    assert cfg.examples_per_variant == 24  # equals length


def test_config_single_variant_exact_fixed():
    # All fixed slots have exact values → single-variant
    cfg = VariantDatasetConfig(
        pipeline_spec="circle+fixed(radius=0.5)",
        length=100,
        min_examples_per_variant=10,  # ignored for single-variant
        seed=0, image_size=32, shard_size=500,
    )
    assert cfg.num_variants == 1
    assert cfg.examples_per_variant == 100


def test_config_single_variant_non_divisible_length_ok():
    # Single-variant: no divisibility requirement
    cfg = VariantDatasetConfig(
        pipeline_spec="circle+fixed(radius=0.5)",
        length=77,
        min_examples_per_variant=10,
        seed=0, image_size=32, shard_size=500,
    )
    assert cfg.num_variants == 1
    assert cfg.examples_per_variant == 77


# ---------------------------------------------------------------------------
# VariantDatasetConfig — multi-variant (infinite)
# ---------------------------------------------------------------------------

def test_config_multi_variant_num_variants():
    cfg = make_config_fixed()  # length=24, min_epv=4 → 6 variants
    assert cfg.num_variants == 6
    assert cfg.examples_per_variant == 4


def test_config_num_shards():
    assert make_config_fixed(length=24, shard_size=3).num_shards == 2
    assert make_config_fixed(length=28, shard_size=3).num_shards == 3


def test_config_shard_length_uniform():
    config = make_config_fixed(length=24, shard_size=3)
    assert config.shard_length(0) == 3
    assert config.shard_length(1) == 3


def test_config_shard_length_partial_last():
    config = make_config_fixed(length=28, shard_size=3)
    assert config.shard_length(0) == 3
    assert config.shard_length(1) == 3
    assert config.shard_length(2) == 1


def test_config_length_not_divisible_raises():
    with pytest.raises(ValueError, match="must be divisible"):
        make_config_fixed(length=25, min_examples_per_variant=4)


def test_config_num_augments_no_fixed():
    assert make_config(pipeline_spec="circle").num_augments == 0


def test_config_num_augments_with_fixed():
    assert make_config_fixed().num_augments == 1


def test_config_save_load_roundtrip(tmp_path):
    config = make_config_fixed()
    path = tmp_path / "config.yaml"
    config.save(path)
    loaded = VariantDatasetConfig.load(path)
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


# ---------------------------------------------------------------------------
# generate_and_save — tensor shapes (no fixed / single-variant)
# ---------------------------------------------------------------------------

def test_params_shape_no_fixed(dataset_dir):
    # circle single-variant: N=1, E=length=24, A=0 → shape (1, 24, 1, 3, 4)
    params = torch.load(dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    assert params.shape == (1, 24, 1, 3, 4)


def test_images_shape_no_fixed(dataset_dir):
    images = np.load(dataset_dir / "shard_0000" / "images.npz")["images"]
    assert images.shape == (1 * 24, 32, 32, 4)  # (N*E, H, W, C)
    assert images.dtype == np.uint8


# ---------------------------------------------------------------------------
# generate_and_save — tensor shapes (with fixed / multi-variant)
# ---------------------------------------------------------------------------

def test_params_shape_with_fixed(fixed_dataset_dir):
    # circle multi-variant: N=3, E=4, A=1 → shape (3, 4, 2, 3, 4)
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    assert params.shape == (3, 4, 2, 3, 4)


def test_images_shape_with_fixed(fixed_dataset_dir):
    images = np.load(fixed_dataset_dir / "shard_0000" / "images.npz")["images"]
    assert images.shape == (3 * 4, 32, 32, 4)
    assert images.dtype == np.uint8


def test_fixed_model_params_have_null_at_fixed_slot(fixed_dataset_dir):
    # pipeline: fixed(radius) — radius is slot index 2 for circle
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    model_params = params[:, :, -1, :, :]  # (N, E, P, 4)
    assert torch.all(model_params[:, :, 2, 0] == 0.0)


def test_original_params_not_null_at_fixed_slot(fixed_dataset_dir):
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, :, 0, :, :]  # (N, E, P, 4)
    assert torch.all(orig_params[:, :, 2, 0] == 3.0)  # Length type label


def test_fixed_value_constant_within_variant(fixed_dataset_dir):
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, :, 0, :, :]  # (N, E, P, 4)
    for v in range(orig_params.shape[0]):
        radius_values = orig_params[v, :, 2, 1]
        assert torch.allclose(radius_values, radius_values[0].expand_as(radius_values))


def test_fixed_value_varies_across_variants(fixed_dataset_dir):
    params = torch.load(fixed_dataset_dir / "shard_0000" / "params.pt", weights_only=True)
    orig_params = params[:, :, 0, :, :]  # (N, E, P, 4)
    variant_radii = orig_params[:, 0, 2, 1]
    assert not torch.allclose(variant_radii, variant_radii[0].expand_as(variant_radii))


# ---------------------------------------------------------------------------
# generate_and_save — partial shard_indices
# ---------------------------------------------------------------------------

def test_partial_shard_generation(tmp_path):
    config = make_config_fixed()
    save_dir = tmp_path / "partial"
    save_dir.mkdir()
    config.save(save_dir / VariantDataset.CONFIG_FILE)
    VariantDataset.generate_and_save(config, save_dir, logger, shard_indices=[0])
    assert (save_dir / "shard_0000" / "params.pt").exists()
    assert not (save_dir / "shard_0001").exists()


# ---------------------------------------------------------------------------
# load_from_dir / __getitem__
# ---------------------------------------------------------------------------

def test_load_len_single_variant(dataset_dir):
    ds = VariantDataset.load_from_dir(dataset_dir, logger, mode="images")
    assert len(ds) == 1


def test_load_len_multi_variant(fixed_dataset_dir):
    ds = VariantDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    assert len(ds) == 6


def test_getitem_shapes_single_variant(dataset_dir):
    ds = VariantDataset.load_from_dir(dataset_dir, logger, mode="images")
    params, images = ds[0]
    assert params.shape == (24, 3, 4)       # (E=length, P, 4)
    assert images.shape == (24, 32, 32, 4)


def test_getitem_shapes_multi_variant(fixed_dataset_dir):
    ds = VariantDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    params, images = ds[0]
    assert params.shape == (4, 3, 4)        # (E=min_epv, P, 4)
    assert images.shape == (4, 32, 32, 4)


def test_getitem_model_params_no_fixed(dataset_dir):
    ds = VariantDataset.load_from_dir(dataset_dir, logger, mode="images")
    params, _ = ds[0]
    assert torch.all(params[:, :, 0] != 0.0)


def test_getitem_model_params_with_fixed(fixed_dataset_dir):
    ds = VariantDataset.load_from_dir(fixed_dataset_dir, logger, mode="images")
    params, _ = ds[0]
    assert torch.all(params[:, 2, 0] == 0.0)


def test_load_max_variants(fixed_dataset_dir):
    ds = VariantDataset.load_from_dir(fixed_dataset_dir, logger, mode="images", max_variants=4)
    assert len(ds) == 4


def test_load_mode_latents_raises_without_latents(dataset_dir):
    with pytest.raises(FileNotFoundError, match="Latents file not found"):
        VariantDataset.load_from_dir(dataset_dir, logger, mode="latents")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_same_seed_same_data(tmp_path):
    config = make_config_fixed(seed=42)
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    VariantDataset.generate_and_save(config, dir_a, logger)
    VariantDataset.generate_and_save(config, dir_b, logger)
    p_a = torch.load(dir_a / "shard_0000" / "params.pt", weights_only=True)
    p_b = torch.load(dir_b / "shard_0000" / "params.pt", weights_only=True)
    assert torch.allclose(p_a, p_b)


def test_different_seed_different_data(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    VariantDataset.generate_and_save(make_config_fixed(seed=0), dir_a, logger)
    VariantDataset.generate_and_save(make_config_fixed(seed=1), dir_b, logger)
    p_a = torch.load(dir_a / "shard_0000" / "params.pt", weights_only=True)
    p_b = torch.load(dir_b / "shard_0000" / "params.pt", weights_only=True)
    assert not torch.allclose(p_a, p_b)
