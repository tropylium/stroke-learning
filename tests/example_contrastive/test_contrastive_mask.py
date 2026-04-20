"""Tests for ``contrastive_mask`` in supcon_loss / nt_xent_loss.

The mask excludes samples on both axes: a masked sample neither anchors a
row nor serves as a positive/negative candidate for any other row.  Verified
by constructing a padded batch whose masked slice is arbitrary junk, and
checking the returned loss matches the equivalent un-padded batch.
"""
import pytest
import torch
import torch.nn.functional as F

from src.example_contrastive.setup import nt_xent_loss, supcon_loss

TEMPERATURE = 0.07
D = 32


def _batch(B: int, n_types: int, seed: int = 0):
    torch.manual_seed(seed)
    idx = torch.arange(n_types).repeat_interleave(B // n_types)
    return torch.randn(B, D), torch.randn(B, D), idx


# ── No-op mask ──────────────────────────────────────────────────────────────

class TestAllOnesMask:
    """Mask of all True == no mask at all (for both losses)."""

    def _check(self, loss_fn, with_labels: bool):
        z_a, z_b, idx = _batch(B=12, n_types=3, seed=0)
        args = (z_a, z_b, idx, TEMPERATURE) if with_labels else (z_a, z_b, TEMPERATURE)
        loss_no_mask, pos_no, neg_no = loss_fn(*args)
        mask = torch.ones(12, dtype=torch.bool)
        loss_mask, pos_m, neg_m = loss_fn(*args, contrastive_mask=mask)
        assert torch.allclose(loss_no_mask, loss_mask, atol=1e-6)
        assert torch.allclose(pos_no, pos_m)
        assert torch.allclose(neg_no, neg_m)

    def test_supcon(self):
        self._check(supcon_loss, with_labels=True)

    def test_nt_xent(self):
        self._check(nt_xent_loss, with_labels=False)


# ── Masked samples are fully excluded ───────────────────────────────────────

class TestMaskedSamplesExcluded:
    """Appending junk samples with mask=False must not change the loss.

    If the mask truly excludes both rows AND columns, the padded batch's
    loss must exactly equal the unpadded batch's loss.
    """

    def _check(self, loss_fn, with_labels: bool):
        # Base batch of 8 real samples.
        z_a, z_b, idx = _batch(B=8, n_types=2, seed=1)
        base_args = (z_a, z_b, idx, TEMPERATURE) if with_labels else (z_a, z_b, TEMPERATURE)
        base_loss, base_pos, base_neg = loss_fn(*base_args)

        # Append 4 junk samples with high-magnitude random values; mask them off.
        junk_a = torch.randn(4, D) * 10
        junk_b = torch.randn(4, D) * 10
        junk_idx = torch.full((4,), 42)  # not used since masked
        z_a_p = torch.cat([z_a, junk_a], dim=0)
        z_b_p = torch.cat([z_b, junk_b], dim=0)
        idx_p = torch.cat([idx, junk_idx], dim=0) if with_labels else None
        mask = torch.cat([torch.ones(8, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)])

        padded_args = (
            (z_a_p, z_b_p, idx_p, TEMPERATURE) if with_labels else (z_a_p, z_b_p, TEMPERATURE)
        )
        pad_loss, pad_pos, pad_neg = loss_fn(*padded_args, contrastive_mask=mask)

        assert torch.allclose(base_loss, pad_loss, atol=1e-5)
        assert torch.allclose(base_pos,  pad_pos,  atol=1e-5)
        assert torch.allclose(base_neg,  pad_neg,  atol=1e-5)

    def test_supcon(self):
        self._check(supcon_loss, with_labels=True)

    def test_nt_xent(self):
        self._check(nt_xent_loss, with_labels=False)


# ── All-masked edge case ────────────────────────────────────────────────────

class TestAllMasked:
    """Fully masked batch → loss 0, no NaN/Inf leakage into backward."""

    def _check(self, loss_fn, with_labels: bool):
        z_a, z_b, idx = _batch(B=6, n_types=2, seed=2)
        z_a.requires_grad_(True)
        z_b.requires_grad_(True)
        mask = torch.zeros(6, dtype=torch.bool)
        args = (z_a, z_b, idx, TEMPERATURE) if with_labels else (z_a, z_b, TEMPERATURE)

        loss, pos_sim, neg_sim = loss_fn(*args, contrastive_mask=mask)
        assert torch.isfinite(loss)
        assert loss.item() == 0.0
        # Backward must not produce NaN grads even though loss=0.
        loss.backward()
        assert not torch.isnan(z_a.grad).any()
        assert not torch.isnan(z_b.grad).any()

    def test_supcon(self):
        self._check(supcon_loss, with_labels=True)

    def test_nt_xent(self):
        self._check(nt_xent_loss, with_labels=False)


# ── Gradient flow on masked samples ─────────────────────────────────────────

class TestMaskedGradients:
    """Masked samples should receive zero gradient from the contrastive loss."""

    def _check(self, loss_fn, with_labels: bool):
        z_a, z_b, idx = _batch(B=10, n_types=2, seed=3)
        z_a.requires_grad_(True)
        z_b.requires_grad_(True)
        # Mask out the last two samples.
        mask = torch.cat([torch.ones(8, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)])
        args = (z_a, z_b, idx, TEMPERATURE) if with_labels else (z_a, z_b, TEMPERATURE)

        loss, _, _ = loss_fn(*args, contrastive_mask=mask)
        loss.backward()

        # Last two rows of each view should have zero grad; first 8 should not.
        assert torch.allclose(z_a.grad[8:], torch.zeros_like(z_a.grad[8:]))
        assert torch.allclose(z_b.grad[8:], torch.zeros_like(z_b.grad[8:]))
        assert z_a.grad[:8].abs().sum() > 0
        assert z_b.grad[:8].abs().sum() > 0

    def test_supcon(self):
        self._check(supcon_loss, with_labels=True)

    def test_nt_xent(self):
        self._check(nt_xent_loss, with_labels=False)


# ── recon_as_negatives=True ─────────────────────────────────────────────────

class TestReconAsNegatives:
    """Weaker masking: recon columns survive as negatives for contrastive rows."""

    def test_recon_anchors_still_zeroed_supcon(self):
        # A batch where half the strokes are recon-only.  Their rows must
        # never contribute to the loss; the only difference between the
        # modes is whether recon columns appear in the denominator.
        z_a, z_b, idx = _batch(B=8, n_types=4, seed=4)
        mask = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0], dtype=torch.bool)

        # Base: the 4 contrastive samples on their own.
        keep = mask
        base_loss, _, _ = supcon_loss(
            z_a[keep], z_b[keep], idx[keep], TEMPERATURE,
        )

        # Strict mode must match base exactly: recon samples are invisible.
        strict_loss, _, _ = supcon_loss(
            z_a, z_b, idx, TEMPERATURE,
            contrastive_mask=mask, recon_as_negatives=False,
        )
        assert torch.allclose(base_loss, strict_loss, atol=1e-5)

        # Weaker mode: recon columns enter the denominator as negatives, so
        # the contrastive rows' loss generally differs from the base.
        weak_loss, _, _ = supcon_loss(
            z_a, z_b, idx, TEMPERATURE,
            contrastive_mask=mask, recon_as_negatives=True,
        )
        assert torch.isfinite(weak_loss)
        assert not torch.allclose(base_loss, weak_loss, atol=1e-3)

    def test_recon_anchors_still_zeroed_nt_xent(self):
        z_a, z_b, _ = _batch(B=8, n_types=4, seed=5)
        mask = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0], dtype=torch.bool)

        base_loss, _, _ = nt_xent_loss(z_a[mask], z_b[mask], TEMPERATURE)
        strict_loss, _, _ = nt_xent_loss(
            z_a, z_b, TEMPERATURE, contrastive_mask=mask, recon_as_negatives=False,
        )
        weak_loss, _, _ = nt_xent_loss(
            z_a, z_b, TEMPERATURE, contrastive_mask=mask, recon_as_negatives=True,
        )
        assert torch.allclose(base_loss, strict_loss, atol=1e-5)
        assert torch.isfinite(weak_loss)
        assert not torch.allclose(base_loss, weak_loss, atol=1e-3)

    def test_recon_columns_receive_gradient_supcon(self):
        # Under weaker masking, recon-only samples should receive gradient
        # via their appearance in other rows' softmax denominators.
        z_a, z_b, idx = _batch(B=8, n_types=4, seed=6)
        z_a.requires_grad_(True)
        z_b.requires_grad_(True)
        mask = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0], dtype=torch.bool)

        loss, _, _ = supcon_loss(
            z_a, z_b, idx, TEMPERATURE,
            contrastive_mask=mask, recon_as_negatives=True,
        )
        loss.backward()

        recon_rows = ~mask
        assert z_a.grad[recon_rows].abs().sum() > 0
        assert z_b.grad[recon_rows].abs().sum() > 0
