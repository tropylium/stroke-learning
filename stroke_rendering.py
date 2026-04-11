import logging

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb
from src.training.stroke_rendering import setup_dataset, setup_model, setup_stroke
from src.training.utils import (
    evaluate,
    get_image_channels,
    setup_logging,
    setup_output_dir,
    train_epoch,
)


@hydra.main(version_base=None, config_path="config", config_name="stroke_rendering")
def main(config: DictConfig) -> None:
    # Setup output directory
    output_dir = setup_output_dir("stroke_rendering", config.get("name", ""))

    # Setup logging
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    logger.info(f"Output directory: {output_dir}")

    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info(f"Storing dataset tensors on {device}")
    full_dataset = setup_dataset(config, logger, device=device)

    stroke = full_dataset.config.stroke
    logger.info(f"Using stroke: {stroke.config}")

    # Enrich config with full stroke dataset metadata (makes stroke_dataset.* available)
    config_dict = OmegaConf.to_container(config, resolve=True)
    config_dict["stroke_dataset"] = full_dataset.config.to_dict()
    config = OmegaConf.create(config_dict)

    image_type = config.stroke_dataset.image_type
    image_channels = get_image_channels(image_type)
    logger.info(f"Using image type: {image_type} ({image_channels} channels)")

    config_path = output_dir / "config.yaml"
    OmegaConf.save(config, config_path)
    logger.info(f"Config saved to {config_path}")

    # Split into train/test
    train_dataset = torch.utils.data.Subset(
        full_dataset, range(config.training.train_size)
    )
    test_dataset = torch.utils.data.Subset(
        full_dataset,
        range(config.training.train_size, config.training.train_size + config.training.test_size),
    )

    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
    )

    param_dim = stroke.param_dim()
    logger.info(
        f"Dataset: {full_dataset.config.length} samples, param_dim={param_dim}"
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
        f"Output size: {image_channels}x{config.stroke_dataset.image_size}x{config.stroke_dataset.image_size}"
    )
    logger.info("=" * 80 + "\n")

    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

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

        # Log training loss
        if epoch % config.wandb.log_interval == 0:
            wandb.log(
                {"train_loss": train_loss, "lr": config.training.learning_rate},
                step=epoch,
            )
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

        # Evaluate on test set
        if epoch % config.wandb.test_interval == 0:
            test_loss, vis_grid = evaluate(
                model, test_dataloader, device,
                vis_batch_size=config.wandb.vis_batch_size,
            )
            log = {"test_loss": test_loss}
            if vis_grid is not None:
                log["vis/target_vs_pred"] = vis_grid
            wandb.log(log, step=epoch)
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
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": OmegaConf.to_container(config, resolve=True),
            "final_test_loss": final_test_loss,
            "epoch": config.training.epochs,
        },
        model_path,
    )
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
