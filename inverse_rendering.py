import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb
from src.training.inverse_rendering import (
    evaluate,
    setup_dataset,
    setup_model,
    setup_stroke,
    train_epoch,
)
from src.training.utils import get_image_channels, setup_logging, setup_output_dir


@hydra.main(version_base=None, config_path="config", config_name="inverse_rendering")
def main(config: DictConfig) -> None:
    # Setup output directory
    output_dir = setup_output_dir("inverse_rendering", config.get("name", ""))

    # Setup logging
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    logger.info(f"Output directory: {output_dir}")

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
    # Pass device to dataset for GPU storage if num_workers=0
    dataset_device = device if config.training.num_workers == 0 else None
    if dataset_device is not None:
        logger.info(f"Storing dataset tensors on {dataset_device} (num_workers=0)")
    full_dataset = setup_dataset(stroke, config, logger, device=dataset_device)

    # Save config enriched with full dataset metadata loaded from disk
    config_path = output_dir / "config.yaml"
    config_dict = OmegaConf.to_container(config, resolve=True)
    config_dict["dataset"].update(full_dataset.config.to_dict())
    with open(config_path, "w") as f:
        OmegaConf.save(OmegaConf.create(config_dict), f)
    logger.info(f"Config saved to {config_path}")

    # Split into train/test
    train_dataset = torch.utils.data.Subset(
        full_dataset, range(config.training.train_size)
    )
    test_dataset = torch.utils.data.Subset(
        full_dataset, range(config.training.train_size, config.dataset.length)
    )

    # Create dataloaders
    # Note: pin_memory only if dataset is on CPU (dataset_device is None)
    pin_memory = (dataset_device is None) and (device.type == "cuda")
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        shuffle=True,
        pin_memory=pin_memory,
    )
    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        pin_memory=pin_memory,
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
        f"Final channels: {model.final_channels}, Final spatial size: {model.final_spatial_size}x{model.final_spatial_size}"
    )
    logger.info(
        f"Input size: {image_channels}x{config.dataset.image_size}x{config.dataset.image_size}"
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
                "model/final_channels": model.final_channels,
                "model/final_spatial_size": model.final_spatial_size,
            },
            step=0,
        )

    # Training loop
    logger.info(f"Starting training for {config.training.epochs} epochs...")
    for epoch in range(config.training.epochs):
        train_loss = train_epoch(model, stroke, train_dataloader, optimizer, device)
        scheduler.step()

        # Log training loss
        if epoch % config.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

        # Evaluate on test set
        if epoch % config.wandb.test_interval == 0:
            test_loss = evaluate(model, stroke, test_dataloader, device)
            wandb.log({"test_loss": test_loss}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Test Loss: {test_loss:.6f}"
            )

    # Final evaluation
    logger.info("Running final evaluation...")
    final_test_loss = evaluate(model, stroke, test_dataloader, device)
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
