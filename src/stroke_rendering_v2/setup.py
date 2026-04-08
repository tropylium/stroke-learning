import logging
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb
from src.stroke_rendering_v2.model import StrokeRenderer, build_stroke_renderer
from src.strokes_v2.stroke_dataset import (IMAGE_CHANNELS, StrokeDataset,
                                           StrokeDatasetConfig)
from src.strokes_v2.stroke_embedder import (StrokeEmbedder,
                                            build_stroke_embedder)


def setup_dataset(
    config: DictConfig,
    logger: logging.Logger,
    device: torch.device = None,
) -> StrokeDataset:
    """Load StrokeDataset from disk.

    Resolves the dataset directory in priority order:
      1. config.stroke_dataset.save_dir — used when non-empty (e.g. saved run config).
      2. config.stroke_name — shorthand that maps to "data/{stroke_name}".
    """
    if config.stroke_dataset:
        save_dir = Path(config.stroke_dataset.save_dir)
    else:
        save_dir = Path(f"strokes/{config.stroke_name}")
    return StrokeDataset.load_from_dir(save_dir, logger=logger, device=device)


def setup_models(
    config: DictConfig,
    dataset: StrokeDataset,
    logger: logging.Logger,
) -> tuple[StrokeEmbedder, StrokeRenderer]:
    """Instantiate stroke embedder and renderer from config.

    Injects dataset-derived fields that the user should not have to specify:
      - stroke_embedder: num_stroke_params  (from stroke class)
      - stroke_renderer: image_size, image_channels  (always 128 / 4 for RGBA)

    Asserts that embedding_dim is consistent between the two models.
    """
    num_stroke_params = dataset.num_params
    image_size = dataset.config.image_size

    embedder_dict = OmegaConf.to_container(config.stroke_embedder, resolve=True)
    embedder_dict["num_stroke_params"] = num_stroke_params
    embedder = build_stroke_embedder(OmegaConf.create(embedder_dict))

    renderer_dict = OmegaConf.to_container(config.stroke_renderer, resolve=True)
    renderer_dict["image_size"] = image_size
    renderer_dict["image_channels"] = IMAGE_CHANNELS
    renderer = build_stroke_renderer(OmegaConf.create(renderer_dict))

    assert embedder.config.embedding_dim == renderer.config.embedding_dim, (
        f"embedding_dim mismatch: stroke_embedder={embedder.config.embedding_dim}, "
        f"stroke_renderer={renderer.config.embedding_dim}"
    )

    embedder_params = sum(p.numel() for p in embedder.parameters())
    renderer_params = sum(p.numel() for p in renderer.parameters())
    logger.info(
        f"StrokeEmbedder ({type(embedder).__name__}): {embedder_params:,} params | "
        f"StrokeRenderer ({type(renderer).__name__}): {renderer_params:,} params | "
        f"Total: {embedder_params + renderer_params:,} params"
    )
    return embedder, renderer


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def balanced_loss(
    pred: torch.Tensor, target: torch.Tensor, epsilon: float = 0.01
) -> torch.Tensor:
    """
    Balanced MSE loss that weights foreground and background pixels equally
    regardless of how many pixels each region occupies.

    Foreground is defined as pixels where target alpha > epsilon.
    Each region's mean squared error (over all 4 channels) is computed
    independently, then the two means are averaged to produce a scalar.

    Args:
        pred:    (B, 4, H, W) predicted image in [0, 1]
        target:  (B, 4, H, W) target image in [0, 1]
        epsilon: alpha threshold separating foreground from background
    """
    ALPHA_CHANNEL = 3

    # (B, H, W) spatial mask based on target alpha
    fg_mask = target[:, ALPHA_CHANNEL, :, :] > epsilon  # (B, H, W)
    bg_mask = ~fg_mask

    # Expand to all channels: (B, 4, H, W)
    fg_mask_4c = fg_mask.unsqueeze(1).expand_as(pred)
    bg_mask_4c = bg_mask.unsqueeze(1).expand_as(pred)

    sq_err = (pred - target) ** 2  # (B, 4, H, W)

    fg_count = fg_mask_4c.sum().clamp(min=1)
    bg_count = bg_mask_4c.sum().clamp(min=1)

    fg_loss = sq_err[fg_mask_4c].sum() / fg_count
    bg_loss = sq_err[bg_mask_4c].sum() / bg_count

    return fg_loss + bg_loss


def get_loss_fn(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if name == "mse":
        return mse_loss
    elif name == "balanced":
        return balanced_loss
    else:
        raise ValueError(f"Unknown loss function: {name}")


def train_epoch(
    embedder: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = mse_loss,
) -> float:
    embedder.train()
    renderer.train()
    total_loss = 0.0
    for stroke_params, images in dataloader:
        stroke_params = stroke_params.to(device)
        images = images.to(device)
        optimizer.zero_grad()
        embedding = embedder(stroke_params)
        pred = renderer(embedding)
        loss = loss_fn(pred, images)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    embedder: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    vis_batch_size: int | None = None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = mse_loss,
) -> tuple[float, "wandb.Image | None"]:
    """Evaluate the model and optionally produce a visualisation grid.

    Args:
        vis_batch_size: If set, slice this many items from the last batch to
            build an interleaved (target | predicted) image grid. Assumes
            batch_size >= vis_batch_size.

    Returns:
        (avg_loss, vis_image) where vis_image is a wandb.Image or None.
    """
    embedder.eval()
    renderer.eval()
    total_loss = 0.0
    last_targets = last_preds = None

    for stroke_params, images in dataloader:
        stroke_params = stroke_params.to(device)
        images = images.to(device)
        embedding = embedder(stroke_params)
        pred = renderer(embedding)
        total_loss += loss_fn(pred, images).item()
        last_targets, last_preds = images, pred

    avg_loss = total_loss / len(dataloader)

    if vis_batch_size is None:
        return avg_loss

    n = min(vis_batch_size, last_targets.shape[0])
    targets = last_targets[:n].cpu().clamp(0, 1)
    preds = last_preds[:n].cpu().clamp(0, 1)
    # interleave: [target_0, pred_0, target_1, pred_1, ...]
    interleaved = torch.stack([targets, preds], dim=1).reshape(2 * n, *targets.shape[1:])
    grid = vutils.make_grid(interleaved, nrow=2, padding=2)
    grid_np = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return avg_loss, wandb.Image(grid_np, caption="left=target  right=pred")


def save_checkpoint(
    run_dir: Path,
    embedder: StrokeEmbedder,
    renderer: StrokeRenderer,
    config: DictConfig,
    epoch: int,
    test_loss: float,
    name: str = "final",
) -> None:
    """Save embedder and renderer as separate checkpoint files.

    Each file contains the model state_dict and its full Pydantic config (with
    all injected fields), so load_checkpoint can reconstruct models without
    consulting any external config.
    """
    run_meta = {
        "config": OmegaConf.to_container(config, resolve=True),
        "epoch": epoch,
        "test_loss": test_loss,
    }
    torch.save(
        {"state_dict": embedder.state_dict(), "model_config": embedder.config.model_dump(), **run_meta},
        run_dir / f"{name}_embedder.pt",
    )
    torch.save(
        {"state_dict": renderer.state_dict(), "model_config": renderer.config.model_dump(), **run_meta},
        run_dir / f"{name}_renderer.pt",
    )


def load_checkpoint(
    run_dir: Path,
    checkpoint_name: str = "final",
    device: torch.device = torch.device("cpu"),
) -> tuple[DictConfig, StrokeEmbedder, StrokeRenderer, dict]:
    """Load config, embedder, and renderer from a saved checkpoint.

    Args:
        run_dir: Path to training run directory (e.g. runs/stroke_rendering_v2/...).
        checkpoint_name: Checkpoint prefix (default: "final").
        device: Device to load models onto.

    Returns:
        (config, embedder, renderer, metadata_dict)
    """
    config = OmegaConf.load(run_dir / "config.yaml")

    embedder_ckpt = torch.load(
        run_dir / f"{checkpoint_name}_embedder.pt", map_location=device, weights_only=False
    )
    renderer_ckpt = torch.load(
        run_dir / f"{checkpoint_name}_renderer.pt", map_location=device, weights_only=False
    )

    embedder = build_stroke_embedder(OmegaConf.create(embedder_ckpt["model_config"]))
    renderer = build_stroke_renderer(OmegaConf.create(renderer_ckpt["model_config"]))

    embedder.load_state_dict(embedder_ckpt["state_dict"])
    renderer.load_state_dict(renderer_ckpt["state_dict"])
    embedder = embedder.to(device).eval()
    renderer = renderer.to(device).eval()

    return config, embedder, renderer, embedder_ckpt
