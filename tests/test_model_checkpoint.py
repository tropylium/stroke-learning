"""Smoke tests for the save() / load() checkpoint interface on all four model base classes.

Each test:
  1. Builds a small model from config.
  2. Runs a forward pass and records the output.
  3. Saves the model to a temp directory.
  4. Checks that config.yaml was written and is readable as plain YAML.
  5. Loads the model back via the class-method loader.
  6. Verifies state-dict equality and forward-pass output equality.
"""
import yaml
import torch
import pytest

# Register all concrete implementations before the tests run.
import src.strokes_v2.stroke_embedders          # noqa: F401 — registers param_token, fourier, …
import src.strokes_v2.image_embedders           # noqa: F401 — registers latent_patch, …
import src.example_learning_v2.models           # noqa: F401 — registers pooling_transformer
import src.stroke_rendering_v2                  # noqa: F401 — registers dit_renderer, …

from src.strokes_v2.stroke_embedder import build_stroke_embedder, StrokeEmbedder
from src.strokes_v2.image_embedder import build_image_embedder, ImageEmbedder
from src.example_learning_v2.model import build_example_learner, ExampleLearner
from src.stroke_rendering_v2.model import build_stroke_renderer, StrokeRenderer


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _state_dicts_equal(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------
# StrokeEmbedder (ParamTokenEmbedder)
# ---------------------------------------------------------------------------

def test_stroke_embedder_save_load(tmp_path):
    cfg = {"type": "param_token", "max_tokens": 3, "num_freqs": 4, "proj_dim": 64}
    model = build_stroke_embedder(cfg)
    model.eval()

    x = torch.zeros(2, 3, 4)  # (B=2, max_tokens=3, 4)
    with torch.no_grad():
        out_before = model(x)

    ckpt_dir = tmp_path / "stroke_embedder"
    model.save(ckpt_dir)

    # config.yaml must be readable without Python
    assert (ckpt_dir / "config.yaml").exists()
    with open(ckpt_dir / "config.yaml") as f:
        loaded_cfg = yaml.safe_load(f)
    assert loaded_cfg["type"] == "param_token"
    assert loaded_cfg["max_tokens"] == 3
    assert loaded_cfg["proj_dim"] == 64

    assert (ckpt_dir / "weights.pt").exists()

    restored = StrokeEmbedder.load(ckpt_dir)
    assert _state_dicts_equal(model.state_dict(), restored.state_dict())

    with torch.no_grad():
        out_after = restored(x)
    assert torch.allclose(out_before, out_after)


# ---------------------------------------------------------------------------
# ImageEmbedder (LatentPatchEmbedder)
# ---------------------------------------------------------------------------

def test_image_embedder_save_load(tmp_path):
    cfg = {
        "type": "latent_patch",
        "image_size": 32,
        "image_channels": 4,
        "patch_size": 8,
        "embedding_dim": 64,
    }
    model = build_image_embedder(cfg)
    model.eval()

    x = torch.zeros(2, 4, 32, 32)  # (B=2, C=4, H=32, W=32)
    with torch.no_grad():
        out_before = model(x)

    ckpt_dir = tmp_path / "image_embedder"
    model.save(ckpt_dir)

    assert (ckpt_dir / "config.yaml").exists()
    with open(ckpt_dir / "config.yaml") as f:
        loaded_cfg = yaml.safe_load(f)
    assert loaded_cfg["type"] == "latent_patch"
    assert loaded_cfg["image_size"] == 32
    assert loaded_cfg["embedding_dim"] == 64

    assert (ckpt_dir / "weights.pt").exists()

    restored = ImageEmbedder.load(ckpt_dir)
    assert _state_dicts_equal(model.state_dict(), restored.state_dict())

    with torch.no_grad():
        out_after = restored(x)
    assert torch.allclose(out_before, out_after)


# ---------------------------------------------------------------------------
# ExampleLearner (PoolingTransformer)
# ---------------------------------------------------------------------------

def test_example_learner_save_load(tmp_path):
    cfg = {
        "type": "pooling_transformer",
        "hidden_size": 64,
        "num_layers": 2,
        "num_heads": 4,
        "num_examples": 2,
        "cond_dim": 64,
    }
    model = build_example_learner(cfg)
    model.eval()

    # image_tokens: (B=2, E=2, I=4, D=64), stroke_tokens: (B=2, E=2, S=3, D=64)
    img_tokens    = torch.zeros(2, 2, 4, 64)
    stroke_tokens = torch.zeros(2, 2, 3, 64)
    with torch.no_grad():
        out_before = model(img_tokens, stroke_tokens)

    ckpt_dir = tmp_path / "example_learner"
    model.save(ckpt_dir)

    assert (ckpt_dir / "config.yaml").exists()
    with open(ckpt_dir / "config.yaml") as f:
        loaded_cfg = yaml.safe_load(f)
    assert loaded_cfg["type"] == "pooling_transformer"
    assert loaded_cfg["hidden_size"] == 64
    assert loaded_cfg["cond_dim"] == 64

    assert (ckpt_dir / "weights.pt").exists()

    restored = ExampleLearner.load(ckpt_dir)
    assert _state_dicts_equal(model.state_dict(), restored.state_dict())

    with torch.no_grad():
        out_after = restored(img_tokens, stroke_tokens)
    assert torch.allclose(out_before, out_after)


# ---------------------------------------------------------------------------
# StrokeRenderer (DiTRenderer)
# ---------------------------------------------------------------------------

def test_stroke_renderer_save_load(tmp_path):
    cfg = {
        "type": "dit_renderer",
        "embedding_dim": 64,
        "hidden_size": 64,
        "image_size": 32,
        "image_channels": 4,
        "num_layers": 2,
        "num_heads": 4,
        "patch_size": 8,
        "dropout": 0.0,
    }
    model = build_stroke_renderer(cfg)
    model.eval()

    # embedding: (B=2, num_stroke_tokens=1, D=64)
    stroke_emb = torch.zeros(2, 1, 64)
    with torch.no_grad():
        out_before = model(stroke_emb)

    ckpt_dir = tmp_path / "stroke_renderer"
    model.save(ckpt_dir)

    assert (ckpt_dir / "config.yaml").exists()
    with open(ckpt_dir / "config.yaml") as f:
        loaded_cfg = yaml.safe_load(f)
    assert loaded_cfg["type"] == "dit_renderer"
    assert loaded_cfg["hidden_size"] == 64
    assert loaded_cfg["image_size"] == 32

    assert (ckpt_dir / "weights.pt").exists()

    restored = StrokeRenderer.load(ckpt_dir)
    assert _state_dicts_equal(model.state_dict(), restored.state_dict())

    with torch.no_grad():
        out_after = restored(stroke_emb)
    assert torch.allclose(out_before, out_after)
