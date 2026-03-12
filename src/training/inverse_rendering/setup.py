import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.strokes import Stroke, StrokeDataset, get_stroke
from src.training.inverse_rendering.cnn import StrokeCNN, StrokeCNNConfig
from src.training.utils import get_image_channels


def setup_stroke(config: DictConfig) -> Stroke:
    """Setup stroke from config.

    Uses config.stroke_dataset.stroke (full config, e.g. from a saved run) if
    non-empty, otherwise falls back to config.stroke (shorthand name).
    """
    if config.stroke_dataset:
        return get_stroke(OmegaConf.create(dict(config.stroke_dataset.stroke)))
    return get_stroke(OmegaConf.create({"name": config.stroke_type}))


def setup_dataset(
    config: DictConfig, logger: logging.Logger, device: torch.device = None
) -> StrokeDataset:
    """Load StrokeDataset from disk.

    Resolves the dataset directory in priority order:
      1. config.stroke_dataset.save_dir — used when non-empty (e.g. saved run config).
      2. config.stroke — shorthand that maps "name" to "data/{name}".

    Args:
        config: Full Hydra config
        logger: Logger instance
        device: Device to store tensors on. Pass GPU device to avoid transfer overhead.
    """
    if config.stroke_dataset:
        save_dir = Path(config.stroke_dataset.save_dir)
    else:
        save_dir = Path(f"data/{config.stroke_type}")

    return StrokeDataset.load_from_dir(save_dir, logger=logger, device=device)


def setup_model(stroke: Stroke, config: DictConfig) -> StrokeCNN:
    """Setup model with config from Hydra composition.

    Note: For inverse rendering, the model predicts stroke parameters from images.
    Input: image (B, C, H, W) → Output: stroke params (B, param_dim)

    Requires config.stroke_dataset to be populated (i.e. config has been
    enriched after loading the dataset).
    """
    model_config = StrokeCNNConfig(
        stroke_param_dim=stroke.param_dim(),
        image_size=config.stroke_dataset.image_size,
        image_channels=get_image_channels(config.stroke_dataset.image_type),
        num_linear_layers=config.model.num_linear_layers,
        transition_hidden_dim=config.model.transition_hidden_dim,
        num_conv_blocks=config.model.num_conv_blocks,
        use_residual_connections=config.model.use_residual_connections,
    )
    return StrokeCNN(model_config)


def train_epoch(
    model, stroke: Stroke, dataloader, optimizer, device, loss_fn=F.mse_loss
):
    """
    Train model for one epoch (inverse rendering).

    Note: For inverse rendering, dataset returns (params, image) but we need
    to predict params FROM images, so we swap them.

    Args:
        model: PyTorch model
        stroke: Stroke instance
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device (cpu or cuda)
        loss_fn: Loss function (default: MSE)

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for params, images in dataloader:
        # Move data to device
        images = images.to(device)
        params = params.to(device)

        optimizer.zero_grad()
        # Inverse rendering: predict params from images
        predicted_params = model(images)
        loss = loss_fn(
            stroke.canonical_representation(predicted_params),
            stroke.canonical_representation(params),
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, stroke: Stroke, dataloader, device, loss_fn=F.mse_loss):
    """
    Evaluate model on test set (inverse rendering).
    
    Note: For inverse rendering, dataset returns (params, image) but we need
    to predict params FROM images, so we swap them.
    
    Args:
        model: PyTorch model
        dataloader: Evaluation dataloader
        device: Device (cpu or cuda)
        loss_fn: Loss function (default: MSE)
    
    Returns:
        Average loss over the dataset
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for params, images in dataloader:
        # Move data to device
        images = images.to(device)
        params = params.to(device)

        # Inverse rendering: predict params from images
        predicted_params = model(images)
        loss = loss_fn(
            stroke.canonical_representation(predicted_params),
            stroke.canonical_representation(params),
        )
        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def load_checkpoint(
    run_dir: Path,
    logger: logging.Logger,
    checkpoint_name: str = "final_model.pt",
    device: torch.device = torch.device("cpu"),
):
    """
    Load config, stroke, and model from a training run checkpoint.

    Useful for visualization notebooks and resuming training.

    Args:
        run_dir: Path to training run directory
                 (e.g., output/inverse_rendering/2026-02-11--14-30-00_my_run/)
        checkpoint_name: Name of checkpoint file (default: "final_model.pt")
        device: Device to load model on

    Returns:
        Tuple of (config, stroke, model, checkpoint_dict)
        - config: OmegaConf DictConfig from the run
        - stroke: Instantiated Stroke object
        - model: Model with loaded weights, on specified device, in eval mode
        - checkpoint_dict: Full checkpoint dictionary (contains metadata like epoch, loss, etc.)

    Example:
        >>> run_dir = Path("output/inverse_rendering/2026-02-11--14-30-00_test")
        >>> config, stroke, model, ckpt = load_checkpoint(run_dir, device=torch.device("cuda"))
        >>> # Model is ready for inference or visualization
    """
    # Load config
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    config = OmegaConf.load(config_path)

    # Setup stroke from config
    stroke_dataset = setup_dataset(config, logger)
    stroke = stroke_dataset.config.stroke

    # Setup model from config
    model = setup_model(stroke, config)

    # Load checkpoint
    checkpoint_path = run_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return config, stroke_dataset, model, checkpoint
