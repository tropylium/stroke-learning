import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.dataset.example_learning_dataset import (
    ExampleLearningDataset,
    ExampleLearningDatasetConfig,
)
from src.dataset.stroke_dataset import StrokeDataset, StrokeDatasetConfig
from src.strokes.registry import get_stroke
from src.training.example_learning.naive_transformer import (
    NaiveTransformer,
    NaiveTransformerConfig,
)
from src.training.utils import get_image_channels


def setup_dataset(
    config: DictConfig,
    logger: logging.Logger,
    device: torch.device = None,
) -> ExampleLearningDataset:
    """Setup ExampleLearningDataset from Hydra config.

    Args:
        config: Full Hydra config (uses config.dataset)
        logger: Logger instance
        device: Device to store underlying StrokeDataset tensors on. Pass the
                training device when num_workers=0 to avoid transfer overhead.
    """
    stroke_datasets = []
    for sd_cfg in config.dataset.stroke_datasets:
        input_config = StrokeDatasetConfig(
            stroke=get_stroke(sd_cfg.stroke),
            save_dir=Path(sd_cfg.save_dir),
            length=sd_cfg.length,
            seed=sd_cfg.seed,
            image_size=sd_cfg.image_size,
            image_type=sd_cfg.image_type,
        )
        stroke_datasets.append(
            StrokeDataset.load_from_dir(
                Path(sd_cfg.save_dir), logger=logger, device=device, input_config=input_config
            )
        )

    dataset_config = ExampleLearningDatasetConfig(
        stroke_datasets=stroke_datasets,
        num_examples=config.dataset.num_examples,
        length=config.dataset.length,
        seed=config.dataset.seed,
    )
    return ExampleLearningDataset(dataset_config, logger=logger)


def setup_model(config: DictConfig, param_dim: int) -> NaiveTransformer:
    """Setup NaiveTransformer from Hydra config.

    Args:
        config: Full Hydra config (uses config.model and config.dataset)
        param_dim: Stroke parameter dimension (obtained from the dataset)
    """
    image_size = config.dataset.stroke_datasets[0].image_size
    image_channels = get_image_channels(config.dataset.stroke_datasets[0].image_type)

    model_config = NaiveTransformerConfig(
        image_size=image_size,
        image_channels=image_channels,
        embedding_dim=config.model.embedding_dim,
        stroke_param_dim=param_dim,
        num_examples=config.dataset.num_examples,
        num_conv_layers=config.model.num_conv_layers,
        num_attention_heads=config.model.num_attention_heads,
        num_transformer_layers=config.model.num_transformer_layers,
        feedforward_dim=config.model.feedforward_dim,
        dropout=config.model.get("dropout", 0.1),
    )
    return NaiveTransformer(model_config)


def train_epoch(model, stroke, dataloader, optimizer, device, loss_fn=F.mse_loss):
    """Train model for one epoch (example learning).

    Dataset yields (example_images, example_params, query_image, query_params).
    We combine example_images and query_image into the full image sequence that
    NaiveTransformer expects.

    Args:
        model: NaiveTransformer
        stroke: Stroke instance (used for canonical representation of params)
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Training device
        loss_fn: Loss function (default: MSE on predicted vs true query params)

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for example_images, example_params, query_image, query_params in dataloader:
        example_images = example_images.to(device)  # (B, N, C, H, W)
        example_params = example_params.to(device)  # (B, N, param_dim)
        query_image = query_image.to(device)         # (B, C, H, W)
        query_params = query_params.to(device)       # (B, param_dim)

        # Concatenate all images: (B, N+1, C, H, W)
        images = torch.cat([example_images, query_image.unsqueeze(1)], dim=1)

        optimizer.zero_grad()
        predicted_params = model(images, example_params)
        loss = loss_fn(
            stroke.to_canonical_representation(predicted_params),
            stroke.to_canonical_representation(query_params),
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, stroke, dataloader, device, loss_fn=F.mse_loss):
    """Evaluate model on a dataset (example learning).

    Args:
        model: NaiveTransformer
        stroke: Stroke instance (used for canonical representation of params)
        dataloader: Evaluation dataloader
        device: Training device
        loss_fn: Loss function (default: MSE)

    Returns:
        Average loss over the dataset
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for example_images, example_params, query_image, query_params in dataloader:
        example_images = example_images.to(device)
        example_params = example_params.to(device)
        query_image = query_image.to(device)
        query_params = query_params.to(device)

        images = torch.cat([example_images, query_image.unsqueeze(1)], dim=1)
        predicted_params = model(images, example_params)
        loss = loss_fn(
            stroke.to_canonical_representation(predicted_params),
            stroke.to_canonical_representation(query_params),
        )

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def load_checkpoint(
    run_dir: Path,
    checkpoint_name: str = "final_model.pt",
    device: torch.device = torch.device("cpu"),
):
    """Load config and model from a training run checkpoint.

    Args:
        run_dir: Path to training run directory
                 (e.g., output/example_learning/2026-02-11--14-30-00_my_run/)
        checkpoint_name: Name of checkpoint file (default: "final_model.pt")
        device: Device to load model on

    Returns:
        Tuple of (config, model, checkpoint_dict)
        - config: OmegaConf DictConfig from the run
        - model: NaiveTransformer with loaded weights, on specified device, in eval mode
        - checkpoint_dict: Full checkpoint dictionary (epoch, loss, etc.)
    """
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    config = OmegaConf.load(config_path)

    checkpoint_path = run_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    param_dim = checkpoint["param_dim"]
    model = setup_model(config, param_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return config, model, checkpoint
