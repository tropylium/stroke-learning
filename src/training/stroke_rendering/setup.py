import logging
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from src.strokes import Stroke, StrokeDataset, get_stroke
from src.training.stroke_rendering.cnn import StrokeCNN, StrokeCNNConfig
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
    )
    return StrokeCNN(model_config)


def load_checkpoint(
    run_dir: Path,
    checkpoint_name: str = "final_model.pt",
    device: torch.device = torch.device("cpu"),
):
    """
    Load config, stroke, and model from a training run checkpoint.

    Useful for visualization notebooks and resuming training.

    Args:
        run_dir: Path to training run directory
                 (e.g., output/stroke_rendering/2026-02-11--14-30-00_my_run/)
        checkpoint_name: Name of checkpoint file (default: "final_model.pt")
        device: Device to load model on

    Returns:
        Tuple of (config, stroke, model, checkpoint_dict)
        - config: OmegaConf DictConfig from the run
        - stroke: Instantiated Stroke object
        - model: Model with loaded weights, on specified device, in eval mode
        - checkpoint_dict: Full checkpoint dictionary (contains metadata like epoch, loss, etc.)

    Example:
        >>> run_dir = Path("output/stroke_rendering/2026-02-11--14-30-00_test")
        >>> config, stroke, model, ckpt = load_checkpoint(run_dir, device=torch.device("cuda"))
        >>> # Model is ready for inference or visualization
    """
    # Load config
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    config = OmegaConf.load(config_path)

    # Setup stroke from config
    stroke = setup_stroke(config)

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

    return config, stroke, model, checkpoint
