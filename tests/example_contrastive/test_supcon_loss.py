import pytest
import torch
import torch.nn.functional as F

from src.example_contrastive.setup import nt_xent_loss, supcon_loss

TEMPERATURE = 0.07
B = 12
D = 64
N_TYPES = 3


def _make_separated() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All examples of the same type share an identical unit embedding."""
    per_type = B // N_TYPES
    bases = F.normalize(torch.randn(N_TYPES, D), dim=1)
    idx = torch.arange(N_TYPES).repeat_interleave(per_type)
    return bases[idx], bases[idx], idx


def _make_random(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    idx = torch.arange(N_TYPES).repeat_interleave(B // N_TYPES)
    return torch.randn(B, D), torch.randn(B, D), idx


# ── perfectly separated embeddings ───────────────────────────────────────────

class TestSeparatedEmbeddings:
    def setup_method(self):
        self.z_a, self.z_b, self.idx = _make_separated()
        self.loss, self.pos_sim, self.neg_sim = supcon_loss(
            self.z_a, self.z_b, self.idx, TEMPERATURE
        )

    def test_loss_finite(self):
        assert torch.isfinite(self.loss)

    def test_pos_sim_is_one(self):
        # Identical unit embeddings → cosine similarity == 1
        assert abs(self.pos_sim - 1.0) < 1e-4

    def test_neg_sim_less_than_one(self):
        assert self.neg_sim < 0.99

    def test_pos_greater_than_neg(self):
        assert self.pos_sim > self.neg_sim


# ── random (untrained) embeddings ────────────────────────────────────────────

class TestRandomEmbeddings:
    def setup_method(self):
        z_a, z_b, idx = _make_random(seed=0)
        self.loss, self.pos_sim, self.neg_sim = supcon_loss(
            z_a, z_b, idx, TEMPERATURE
        )

    def test_loss_finite(self):
        assert torch.isfinite(self.loss)

    def test_loss_positive(self):
        assert self.loss.item() > 0

    def test_no_structure(self):
        # Random embeddings should have no meaningful separation
        assert abs(self.pos_sim - self.neg_sim) < 0.2


# ── gradient flows ────────────────────────────────────────────────────────────

class TestGradientFlow:
    def test_grad_flows_to_both_views(self):
        torch.manual_seed(1)
        z_a = torch.randn(B, D, requires_grad=True)
        z_b = torch.randn(B, D, requires_grad=True)
        idx = torch.arange(N_TYPES).repeat_interleave(B // N_TYPES)

        loss, _, _ = supcon_loss(z_a, z_b, idx, TEMPERATURE)
        loss.backward()

        assert z_a.grad is not None
        assert z_b.grad is not None
        assert not torch.isnan(z_a.grad).any()
        assert not torch.isnan(z_b.grad).any()


# ── edge case: single stroke type (all pairs are positive) ───────────────────

class TestSingleType:
    def test_no_negatives(self):
        torch.manual_seed(2)
        z_a = torch.randn(8, D)
        z_b = torch.randn(8, D)
        idx = torch.zeros(8, dtype=torch.long)

        loss, pos_sim, neg_sim = supcon_loss(z_a, z_b, idx, TEMPERATURE)

        assert torch.isfinite(loss)
        # neg_sim falls back to 0.0 when there are no negative pairs
        assert neg_sim == 0.0


# ── nt_xent_loss still functional after refactor ─────────────────────────────

class TestNtXent:
    def test_basic(self):
        torch.manual_seed(3)
        z_a = torch.randn(B, D)
        z_b = torch.randn(B, D)

        loss, pos_sim, neg_sim = nt_xent_loss(z_a, z_b, TEMPERATURE)

        assert torch.isfinite(loss)
        assert loss.item() > 0

    def test_separated_pos_gt_neg(self):
        z_a, z_b, _ = _make_separated()
        _, pos_sim, neg_sim = nt_xent_loss(z_a, z_b, TEMPERATURE)
        assert pos_sim > neg_sim
