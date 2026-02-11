import logging
from datetime import datetime
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

import wandb
from src.strokes.registry import get_stroke
from src.strokes.stroke import Stroke
from src.training.inverse_rendering import (StrokeCNN, StrokeCNNConfig,
                                            create_train_test_split,
                                            generate_stroke_dataset)


def setup_logging(output_dir: Path) -> None:
    """Setup logging to file and console."""
    log_file = output_dir / "training.log"

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # Remove any existing handlers
    logger.handlers.clear()
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


def setup_stroke(config: DictConfig) -> Stroke:
    """Setup stroke with config from Hydra composition."""
    stroke_name = config.stroke.name
    stroke_class = get_stroke(stroke_name)
    stroke_config = stroke_class.ConfigClass(**config.stroke)
    stroke = stroke_class(stroke_config)
    return stroke


def setup_output_dir(run_name: str = "") -> Path:
    """
    Create output directory with timestamp and optional name.
    Format: output/inverse_rendering/{timestamp}_{name}
    """
    timestamp = datetime.now().strftime("%Y-%m-%d--%H-%M-%S")
    name = run_name if run_name else "untitled"
    dir_name = f"{timestamp}_{name}"
    output_dir = Path("output/inverse_rendering") / dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for stroke, image in dataloader:
        optimizer.zero_grad()
        # Inverse rendering: predict stroke params from image
        output = model(image)
        loss = F.mse_loss(output, stroke)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate on test set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for stroke, image in dataloader:
        # Inverse rendering: predict stroke params from image
        output = model(image)
        loss = F.mse_loss(output, stroke)
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


@hydra.main(version_base=None, config_path="config", config_name="inverse_rendering")
def main(config: DictConfig) -> None:
    # Setup output directory
    output_dir = setup_output_dir(config.get("name", ""))

    # Setup logging
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    logger.info(f"Output directory: {output_dir}")

    # Save config to output directory
    config_path = output_dir / "config.yaml"
    with open(config_path, "w") as f:
        OmegaConf.save(config, f)
    logger.info(f"Config saved to {config_path}")

    # Validate and set image_type
    image_type = config.dataset.get("image_type", "RGB")
    if image_type not in ["RGB", "RGBA"]:
        raise ValueError(
            f"dataset.image_type must be 'RGB' or 'RGBA', got {image_type}"
        )

    # Automatically set image_channels based on image_type
    if image_type == "RGB":
        image_channels = 3
    else:  # RGBA
        image_channels = 4

    logger.info(f"Using image type: {image_type} ({image_channels} channels)")

    # Instantiate stroke with config from Hydra composition
    stroke = setup_stroke(config)
    logger.info(f"Using stroke: {config.stroke.name} with config: {stroke.config}")

    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    rng = torch.Generator(device)
    rng.manual_seed(config.seed)
    logger.info(f"Using device: {device}")
    torch.set_default_device(device)

    # Generate dataset
    logger.info(f"Generating dataset for {config.stroke.name} strokes...")
    total_size = config.dataset.train_size + config.dataset.test_size
    params, images = generate_stroke_dataset(
        stroke,
        total_size,
        config.dataset.canvas_size,
        rng,
        image_type=image_type,
    )
    logger.info(f"Generated {len(params)} samples with param_dim={stroke.param_dim()}")

    # Create train/test split
    train_dataloader, test_dataloader = create_train_test_split(
        params,
        images,
        config.dataset.train_size,
        config.training.batch_size,
        image_type=image_type,
        stroke=stroke,
    )

    logger.info(
        f"Train set: {config.dataset.train_size} samples, "
        f"Test set: {total_size - config.dataset.train_size} samples"
    )

    # Initialize model (use automatically determined image_channels)
    model_config = StrokeCNNConfig(
        stroke_param_dim=stroke.param_dim(),
        image_size=config.model.image_size,
        image_channels=image_channels,
        num_linear_layers=config.model.num_linear_layers,
        transition_hidden_dim=config.model.transition_hidden_dim,
        num_conv_blocks=config.model.num_conv_blocks,
        use_residual_connections=config.model.use_residual_connections,
    )
    model = StrokeCNN(model_config)
    model = model.to(device)

    # Log model architecture for sanity check
    logger.info("\n" + "=" * 80)
    logger.info("Model Architecture:")
    logger.info("=" * 80)
    logger.info(f"\n{model}")
    logger.info("\n" + "=" * 80)
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(
        f"Final channels: {model.final_channels}, Final spatial size: {model.final_spatial_size}x{model.final_spatial_size}"
    )
    logger.info(
        f"Input size: {image_channels}x{config.model.image_size}x{config.model.image_size}"
    )
    logger.info("=" * 80 + "\n")

    # Setup optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.epochs
    )

    # Initialize WandB (after all initialization is complete to avoid logging failed runs)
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
            "model/final_channels": model.final_channels,
            "model/final_spatial_size": model.final_spatial_size,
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
