import logging
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import yaml
from torch.utils.data import DataLoader

import wandb
from src.stroke_rendering_v2.model import StrokeRenderer, build_stroke_renderer
from src.strokes_v2.augment import Augment, build_augment
from src.strokes_v2.augments import (  # noqa: F401 — ensure Pad is registered
    Pad,
    PadConfig,
)
from src.strokes_v2.stroke_dataset import (IMAGE_CHANNELS, StrokeDataset,
                                           StrokeDatasetConfig)
from src.strokes_v2.stroke_embedder import (StrokeEmbedder,
                                            build_stroke_embedder)
from src.strokes_v2.utils import vae_decode

LATENT_CHANNELS = 4  # VAE latent always has 4 channels


def setup_dataset(
    stroke_dataset: dict | None,
    stroke_name: str,
    logger: logging.Logger,
    device: torch.device = None,
    output_space: str = "pixel",
) -> StrokeDataset:
    """Load StrokeDataset from disk.

    Resolves the dataset directory in priority order:
      1. stroke_dataset["save_dir"] — used when non-None (e.g. saved run config).
      2. stroke_name — shorthand that maps to "strokes/{stroke_name}".

    The dataset mode is derived from output_space:
      "pixel"  → mode="images"  (only images loaded; latents skipped)
      "latent" → mode="latents" (only latents loaded; images skipped)
    """
    if stroke_dataset:
        save_dir = Path(stroke_dataset["save_dir"])
    else:
        save_dir = Path(f"strokes/{stroke_name}")
    mode = "latents" if output_space == "latent" else "images"
    return StrokeDataset.load_from_dir(save_dir, logger=logger, device=device, mode=mode)


def setup_models(
    stroke_embedder: dict,
    stroke_renderer: dict,
    dataset: StrokeDataset,
    logger: logging.Logger,
    output_space: str = "pixel",
) -> tuple[StrokeEmbedder, StrokeRenderer]:
    """Instantiate stroke embedder and renderer from plain config dicts.

    Injects dataset-derived fields that the user should not have to specify:
      - stroke_embedder: num_stroke_params  (from stroke class)
      - stroke_renderer: embedding_dim, image_size, image_channels, num_stroke_tokens

    When output_space='latent', the renderer output size is scaled to the VAE
    latent spatial dimensions (image_size // 8) with LATENT_CHANNELS channels.

    Returns:
        (embedder, renderer, augment) — the augment is delegated to
        setup_augment(embedder, logger); see that function for details.
    """
    num_stroke_params = dataset.num_params

    if output_space == "latent":
        renderer_image_size = dataset.config.image_size // 8
        renderer_image_channels = LATENT_CHANNELS
    else:
        renderer_image_size = dataset.config.image_size
        renderer_image_channels = IMAGE_CHANNELS

    embedder = build_stroke_embedder({**stroke_embedder, "num_stroke_params": num_stroke_params})

    if embedder.num_tokens() > 1 and stroke_renderer.get("type") != "dit_renderer":
        raise ValueError(
            f"Stroke embedder '{stroke_embedder.get('type')}' produces "
            f"{embedder.num_tokens()} tokens, but renderer "
            f"'{stroke_renderer.get('type')}' only supports single-token embeddings. "
            f"Only 'dit_renderer' supports multi-token stroke embeddings."
        )

    renderer = build_stroke_renderer(
        {
            **stroke_renderer,
            "embedding_dim": embedder.embedding_dim(),
            "image_size": renderer_image_size,
            "image_channels": renderer_image_channels,
            "num_stroke_tokens": embedder.num_tokens(),
        }
    )

    embedder_params = sum(p.numel() for p in embedder.parameters())
    renderer_params = sum(p.numel() for p in renderer.parameters())
    logger.info(
        f"StrokeEmbedder ({type(embedder).__name__}): {embedder_params:,} params | "
        f"StrokeRenderer ({type(renderer).__name__}): {renderer_params:,} params | "
        f"Total: {embedder_params + renderer_params:,} params"
    )
    return embedder, renderer


def setup_augment(
    embedder: StrokeEmbedder,
    logger: logging.Logger,
) -> Augment | None:
    """Build the input augment required by the given embedder, or None.

    For multi-token embedders, stroke parameter tensors must be padded to
    num_tokens length before being passed to the embedder.  A Pad augment
    configured for that length is returned automatically.

    For single-token embedders no augment is needed; returns None.
    """
    if embedder.num_tokens() == 1:
        return None
    augment = build_augment({"type": "pad", "max_length": embedder.num_tokens()})
    logger.info(
        f"Pad augment enabled: stroke params will be padded to "
        f"{embedder.num_tokens()} tokens per sample."
    )
    return augment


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


@torch.no_grad()
def to_display_rgb(
    images: torch.Tensor,
    output_space: str,
    vae: Any = None,
) -> torch.Tensor:
    """Convert model output tensors to RGB float tensors suitable for display.

    Args:
        images:       (N, C, H, W) tensor — either RGBA pixel images or VAE latents.
        output_space: "pixel" or "latent".
        vae:          Required when output_space="latent".

    Returns:
        (N, 3, H, W) float32 tensor in [0, 1], composited over a white background
        for pixel mode.
    """
    if output_space == "latent":
        return vae_decode(vae, images).clamp(0, 1)  # (N, 3, H, W)
    # RGBA → composite over white background: out = alpha * rgb + (1 - alpha)
    images = images.clamp(0, 1)
    rgb = images[:, :3]  # (N, 3, H, W)
    alpha = images[:, 3:4]  # (N, 1, H, W)
    return (alpha * rgb + (1 - alpha)).clamp(0, 1)


@torch.no_grad()
def evaluate_all(
    embedder: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    augment: Augment | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate on every batch and return per-sample MSE losses with all tensors.

    Per-sample loss is always MSE regardless of the training loss function, since
    it is used for ranking (best/worst) rather than optimisation.

    Args:
        embedder, renderer: Models in eval mode after this call.
        dataloader:         Test dataloader.
        device:             Compute device.
        augment:            Optional pre-embedder augment (e.g. Pad).

    Returns:
        (avg_loss, per_sample_losses, all_targets, all_preds)
          avg_loss:          scalar mean over all samples.
          per_sample_losses: (N,) CPU tensor.
          all_targets:       (N, C, H, W) CPU tensor.
          all_preds:         (N, C, H, W) CPU tensor.
    """
    embedder.eval()
    renderer.eval()
    all_losses: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_preds: list[torch.Tensor] = []

    for stroke_params, target in dataloader:
        stroke_params = stroke_params.to(device)
        target = target.to(device)
        if augment is not None:
            stroke_params = augment.tensor_forward(stroke_params)
        pred = renderer(embedder(stroke_params))
        per_sample = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
        all_losses.append(per_sample.cpu())
        all_targets.append(target.cpu())
        all_preds.append(pred.cpu())

    losses = torch.cat(all_losses)
    targets = torch.cat(all_targets, dim=0)
    preds = torch.cat(all_preds, dim=0)
    return losses.mean().item(), losses, targets, preds


def train_epoch(
    embedder: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = mse_loss,
    output_space: str = "pixel",
    augment: Augment | None = None,
) -> float:
    embedder.train()
    renderer.train()
    total_loss = 0.0
    for stroke_params, target in dataloader:
        stroke_params = stroke_params.to(device)
        target = target.to(device)
        if augment is not None:
            stroke_params = augment.tensor_forward(stroke_params)
        optimizer.zero_grad()
        embedding = embedder(stroke_params)
        pred = renderer(embedding)
        loss = loss_fn(pred, target)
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
    output_space: str = "pixel",
    vae: Any = None,
    augment: Augment | None = None,
) -> tuple[float, "wandb.Image | None"]:
    """Evaluate the model and optionally produce a visualisation grid.

    Args:
        vis_batch_size: If set, slice this many items from the last batch to
            build an interleaved (target | predicted) image grid. Assumes
            batch_size >= vis_batch_size.
        output_space: "pixel" or "latent". In latent mode, batch[2] is used as
            the training target and both the ground-truth and predicted latents
            are decoded via vae for the visualisation grid.
        vae: Frozen AutoencoderKL required when output_space='latent' and a
            visualisation grid is requested.
        augment: Optional augment applied to stroke parameter tensors before
            each forward pass (e.g. Pad for multi-token embedders).

    Returns:
        (avg_loss, vis_image) where vis_image is a wandb.Image or None.
    """
    embedder.eval()
    renderer.eval()
    total_loss = 0.0
    last_targets = last_preds = None

    for stroke_params, target in dataloader:
        stroke_params = stroke_params.to(device)
        target = target.to(device)
        if augment is not None:
            stroke_params = augment.tensor_forward(stroke_params)
        embedding = embedder(stroke_params)
        pred = renderer(embedding)
        total_loss += loss_fn(pred, target).item()
        last_targets, last_preds = target, pred

    avg_loss = total_loss / len(dataloader)

    if vis_batch_size is None:
        return avg_loss

    n = min(vis_batch_size, last_targets.shape[0])

    if output_space == "latent":
        # Decode ground-truth and predicted latents to RGB for a fair visual comparison.
        # vae_decode already clamps output to [0, 1].
        targets_vis = vae_decode(vae, last_targets[:n]).cpu()  # (n, 3, H, W)
        preds_vis = vae_decode(vae, last_preds[:n]).cpu()      # (n, 3, H, W)
    else:
        targets_vis = last_targets[:n].cpu().clamp(0, 1)  # (n, 4, H, W) RGBA
        preds_vis = last_preds[:n].cpu().clamp(0, 1)      # (n, 4, H, W) RGBA

    # interleave: [target_0, pred_0, target_1, pred_1, ...]
    interleaved = torch.stack([targets_vis, preds_vis], dim=1).reshape(2 * n, *targets_vis.shape[1:])
    grid = vutils.make_grid(interleaved, nrow=2, padding=2)
    grid_np = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return avg_loss, wandb.Image(grid_np, caption="left=target  right=pred")


def save_checkpoint(
    run_dir: Path,
    embedder: StrokeEmbedder,
    renderer: StrokeRenderer,
    config: dict,
    epoch: int,
    test_loss: float,
    name: str = "final",
) -> None:
    """Save embedder and renderer as separate checkpoint files.

    Each file contains the model state_dict and its full Pydantic config (with
    all injected fields), so load_checkpoint can reconstruct models without
    consulting any external config.
    """
    run_meta = {"config": config, "epoch": epoch, "test_loss": test_loss}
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
) -> tuple[dict, StrokeEmbedder, StrokeRenderer, dict]:
    """Load config, embedder, and renderer from a saved checkpoint.

    Args:
        run_dir: Path to training run directory.
        checkpoint_name: Checkpoint prefix (default: "final").
        device: Device to load models onto.

    Returns:
        (config_dict, embedder, renderer, embedder_metadata_dict)
    """
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)

    embedder_ckpt = torch.load(
        run_dir / f"{checkpoint_name}_embedder.pt", map_location=device, weights_only=False
    )
    renderer_ckpt = torch.load(
        run_dir / f"{checkpoint_name}_renderer.pt", map_location=device, weights_only=False
    )

    embedder = build_stroke_embedder(embedder_ckpt["model_config"])
    renderer = build_stroke_renderer(renderer_ckpt["model_config"])

    embedder.load_state_dict(embedder_ckpt["state_dict"])
    renderer.load_state_dict(renderer_ckpt["state_dict"])
    embedder = embedder.to(device).eval()
    renderer = renderer.to(device).eval()

    return config, embedder, renderer, embedder_ckpt
