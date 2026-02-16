import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb
from src.dataset.stroke_dataset import StrokeDataset, StrokeDatasetConfig
from src.strokes.registry import get_stroke
from src.strokes.stroke import Stroke
from src.training.stroke_rendering import StrokeCNN, StrokeCNNConfig
from src.training.utils import (
    evaluate,
    get_image_channels,
    setup_logging,
    setup_output_dir,
    train_epoch,
)


def setup_stroke(config: DictConfig) -> Stroke:
    """Setup stroke with config from Hydra composition."""
    # get_stroke already handles instantiation from DictConfig
    return get_stroke(config.stroke)


def setup_dataset(
    stroke: Stroke, config: DictConfig, logger: logging.Logger
) -> StrokeDataset:
    """Setup dataset with config from Hydra composition."""
    dataset_config = StrokeDatasetConfig(
        stroke=stroke,
        data_dir=Path(config.dataset.data_dir),
        length=config.dataset.length,
        image_size=config.dataset.image_size,
        image_type=config.dataset.image_type,
        seed=config.dataset.seed,
        recreate=config.dataset.recreate,
    )
    return StrokeDataset(dataset_config, logger=logger)


def setup_model(stroke: Stroke, config: DictConfig) -> StrokeCNN:
    """Setup model with config from Hydra composition."""
    model_config = StrokeCNNConfig(
        stroke_param_dim=stroke.param_dim(),
        image_size=config.dataset.image_size,
        image_channels=get_image_channels(config.dataset.image_type),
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
    stroke = setup_stroke(config.stroke)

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


@hydra.main(version_base=None, config_path="config", config_name="stroke_rendering")
def main(config: DictConfig) -> None:
    # Setup output directory
    output_dir = setup_output_dir("stroke_rendering", config.get("name", ""))

    # Setup logging
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    logger.info(f"Output directory: {output_dir}")

    # Save config to output directory
    config_path = output_dir / "config.yaml"
    with open(config_path, "w") as f:
        OmegaConf.save(config, f)
    logger.info(f"Config saved to {config_path}")

    # Instantiate stroke with config from Hydra composition
    stroke = setup_stroke(config)
    logger.info(f"Using stroke: {config.stroke.name} with config: {stroke.config}")

    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Automatically set image_channels based on image_type
    image_type = config.dataset.image_type
    image_channels = get_image_channels(image_type)
    logger.info(f"Using image type: {image_type} ({image_channels} channels)")

    # Create dataset using compositional config
    logger.info(
        f"Creating {config.dataset.name} dataset for {config.stroke.name} strokes..."
    )
    full_dataset = setup_dataset(stroke, config, logger)

    # Split into train/test
    train_dataset = torch.utils.data.Subset(
        full_dataset, range(config.training.train_size)
    )
    test_dataset = torch.utils.data.Subset(
        full_dataset, range(config.training.train_size, config.dataset.length)
    )

    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        shuffle=True,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
    )

    param_dim = stroke.param_dim()
    logger.info(
        f"Dataset created with {config.dataset.length} samples, param_dim={param_dim}"
    )
    logger.info(
        f"Train set: {config.training.train_size} samples, "
        f"Test set: {config.training.test_size} samples"
    )

    # Initialize model
    model = setup_model(stroke, config)
    model = model.to(device)

    # Log model architecture for sanity check
    logger.info("\n" + "=" * 80)
    logger.info("Model Architecture:")
    logger.info("=" * 80)
    logger.info(f"\n{model}")
    logger.info("\n" + "=" * 80)
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(
        f"Initial channels: {model.initial_channels}, Initial spatial size: {model.initial_spatial_size}x{model.initial_spatial_size}"
    )
    logger.info(
        f"Output size: {image_channels}x{config.dataset.image_size}x{config.dataset.image_size}"
    )
    logger.info("=" * 80 + "\n")

    # Setup optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.epochs
    )

    # Initialize WandB (after all initialization is complete to avoid logging failed runs)
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled:
        logger.info("WandB logging is disabled")
        wandb.init(mode="disabled")
    else:
        logger.info("Initializing WandB...")
        wandb_run_name = (
            config.wandb.name if config.wandb.name else config.get("name", None)
        )
        wandb_run_name = (
            wandb_run_name if wandb_run_name else None
        )  # Convert empty string to None

        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=wandb_run_name,
            tags=config.wandb.tags,
            config=OmegaConf.to_container(config, resolve=True),
        )

        # Log model metadata to WandB
        total_params = sum(p.numel() for p in model.parameters())
        wandb.log(
            {
                "model/total_parameters": total_params,
                "model/initial_channels": model.initial_channels,
                "model/initial_spatial_size": model.initial_spatial_size,
            },
            step=0,
        )

    # Training loop
    logger.info(f"Starting training for {config.training.epochs} epochs...")
    for epoch in range(config.training.epochs):
        train_loss = train_epoch(model, train_dataloader, optimizer, device)
        scheduler.step()

        # Log training loss
        if epoch % config.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

        # Evaluate on test set
        if epoch % config.wandb.test_interval == 0:
            test_loss = evaluate(model, test_dataloader, device)
            wandb.log({"test_loss": test_loss}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Test Loss: {test_loss:.6f}"
            )

    # Final evaluation
    logger.info("Running final evaluation...")
    final_test_loss = evaluate(model, test_dataloader, device)
    wandb.log({"final_test_loss": final_test_loss}, step=config.training.epochs)
    logger.info(f"Final Test Loss: {final_test_loss:.6f}")

    # Save model locally (always save to output directory)
    model_path = output_dir / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': OmegaConf.to_container(config, resolve=True),
        'final_test_loss': final_test_loss,
        'epoch': config.training.epochs,
    }, model_path)
    logger.info(f"Model saved to {model_path}")

    # Optionally upload to WandB (controlled by config)
    if config.wandb.get("save_model", False):
        wandb.save(str(model_path))
        logger.info("Model uploaded to WandB")
    else:
        logger.info("Model kept local only (not uploaded to WandB)")

    wandb.finish()
    logger.info(f"Run complete! All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
