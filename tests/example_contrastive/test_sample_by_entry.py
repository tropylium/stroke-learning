"""Smoke tests for ContrastiveDataset.sample_by_entry_idx.

Exercises the "one variant per entry" contract used by the eval / viz
pipeline: for K>1 entries, view A / view B / vis must all be slices of a
single variant's pool; for K==1 entries the behaviour collapses to the
pre-variant API.
"""
import logging
from pathlib import Path

import pytest
import torch

import src.strokes_v2.strokes  # noqa: F401 — registers stroke classes
from src.example_contrastive.dataset import (
    ContrastiveDataset,
    ContrastiveDatasetConfig,
)
from src.strokes_v2.variant_dataset import VariantDataset, VariantDatasetConfig

logger = logging.getLogger(__name__)


def _build_ds(save_dir: Path, spec: str, num_variants: int, E: int) -> VariantDataset:
    """Generate + load a tiny variant dataset, then synthesise fake latents.

    Tests don't load a VAE, so we generate images only and monkey-patch a
    deterministic latent tensor of the right shape.  Good enough for the
    sample-path smoke checks (no model is actually invoked).
    """
    cfg = VariantDatasetConfig(
        pipeline_spec=spec,
        length=num_variants * E,
        min_examples_per_variant=E,
        seed=0,
        image_size=16,
        shard_size=max(num_variants, 1),
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    VariantDataset.generate_and_save(cfg, save_dir, logger)

    ds = VariantDataset.load_from_dir(save_dir, logger, mode="images")
    # Fake latents keyed by (variant, example) so we can assert that a
    # sampled slice stays within one variant.
    V = len(ds)
    lat = torch.zeros(V, E, 4, 2, 2)
    for v in range(V):
        for e in range(E):
            lat[v, e] = v * 100 + e  # unique per (variant, example)
    ds.latents = lat
    ds.mode = "latents"  # __getitem__ now returns (params, latents)
    return ds


@pytest.fixture
def single_variant_ds(tmp_path) -> VariantDataset:
    return _build_ds(tmp_path / "sv", "circle", num_variants=1, E=10)


@pytest.fixture
def multi_variant_ds(tmp_path) -> VariantDataset:
    return _build_ds(tmp_path / "mv", "circle+fixed(radius)", num_variants=4, E=10)


def _make_contrastive(variant_datasets, *, num_examples=2) -> ContrastiveDataset:
    return ContrastiveDataset(
        ContrastiveDatasetConfig(
            variant_datasets=variant_datasets,
            num_examples=num_examples,
            max_num_params=16,
            length=4,
            seed=0,
            allow_single_type=True,
        ),
        logger=logger,
    )


class TestSampleByEntryIdx:
    def test_single_variant_shapes(self, single_variant_ds):
        cd = _make_contrastive([single_variant_ds], num_examples=2)
        va_l, va_p, vb_l, vb_p, vis_l, vis_p = cd.sample_by_entry_idx(
            0, seed=0, vis_batch_size=3,
        )
        assert va_l.shape[0] == 2 and vb_l.shape[0] == 2 and vis_l.shape[0] == 3
        assert va_p.shape[0] == 2 and vb_p.shape[0] == 2 and vis_p.shape[0] == 3

    def test_multi_variant_stays_on_one_variant(self, multi_variant_ds):
        """All of view A, view B, and vis must come from a single variant."""
        cd = _make_contrastive([multi_variant_ds], num_examples=2)
        va_l, _, vb_l, _, vis_l, _ = cd.sample_by_entry_idx(
            0, seed=0, vis_batch_size=3,
        )
        # Recover each sample's variant id from the per-(variant, example)
        # latent encoding set up in the fixture: v*100 + e.  Every sampled
        # row should resolve to the same variant.
        all_vals = torch.cat([
            va_l.reshape(-1)[::16],  # first scalar per example
            vb_l.reshape(-1)[::16],
            vis_l.reshape(-1)[::16],
        ])
        variants = (all_vals // 100).unique()
        assert variants.numel() == 1, (
            f"sample_by_entry_idx drew from multiple variants: {variants.tolist()}"
        )

    def test_deterministic_wrt_seed(self, multi_variant_ds):
        cd = _make_contrastive([multi_variant_ds], num_examples=2)
        a1 = cd.sample_by_entry_idx(0, seed=0, vis_batch_size=3)
        a2 = cd.sample_by_entry_idx(0, seed=0, vis_batch_size=3)
        for t1, t2 in zip(a1, a2):
            assert torch.equal(t1, t2)

    def test_different_seeds_may_pick_different_variants(self, multi_variant_ds):
        cd = _make_contrastive([multi_variant_ds], num_examples=2)
        # Sample with a few different seeds; at least two must end up on
        # different variants, otherwise variant selection is degenerate.
        chosen = set()
        for s in range(8):
            va_l, *_ = cd.sample_by_entry_idx(0, seed=s, vis_batch_size=0)
            chosen.add(int((va_l.reshape(-1)[0].item()) // 100))
        assert len(chosen) >= 2

    def test_mixed_k1_and_kgt1(self, single_variant_ds, multi_variant_ds):
        """sample_eval_views iterates over entries of mixed arity; make sure
        both paths coexist within one ContrastiveDataset."""
        cd = _make_contrastive([single_variant_ds, multi_variant_ds], num_examples=2)
        for k in (0, 1):
            va_l, _, vb_l, _, vis_l, _ = cd.sample_by_entry_idx(
                k, seed=0, vis_batch_size=3,
            )
            assert va_l.shape[0] == 2 and vb_l.shape[0] == 2 and vis_l.shape[0] == 3
