import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

import wandb
from src.training.example_learning import (
    evaluate,
    setup_dataset,
    setup_model,
    train_epoch,
)
from src.training.utils import setup_logging, setup_output_dir


@hydra.main(version_base=None, config_path="config", config_name="example_learning")
def main(config: DictConfig) -> None:
    # Setup output directory and logging
    output_dir = setup_output_dir("example_learning", config.get("name", ""))
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    logger.info(f"Output directory: {output_dir}")

    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Build dataset
    # ExampleLearningDataset generates data on-the-fly from underlying StrokeDatasets;
    # num_workers must be 0 due to shared RNG state.
    logger.info("Setting up dataset...")
    dataset_device = device if config.training.num_workers == 0 else None
    if dataset_device is not None:
        logger.info(f"Storing underlying StrokeDataset tensors on {dataset_device}")
    full_dataset = setup_dataset(config, logger, device=dataset_device)
    stroke = full_dataset.config.stroke_datasets[0].config.stroke

    # Save config enriched with full stroke dataset metadata loaded from disk
    config_path = output_dir / "config.yaml"
    config_dict = OmegaConf.to_container(config, resolve=True)
    for i, sd in enumerate(full_dataset.config.stroke_datasets):
        config_dict["dataset"]["stroke_datasets"][i].update(sd.config.to_dict())
    with open(config_path, "w") as f:
        OmegaConf.save(OmegaConf.create(config_dict), f)
    logger.info(f"Config saved to {config_path}")

    train_size = config.training.train_size
    test_size = config.training.test_size
    assert train_size + test_size <= config.dataset.length, (
        f"train_size ({train_size}) + test_size ({test_size}) "
        f"exceeds dataset length ({config.dataset.length})"
    )

    train_dataset = Subset(full_dataset, range(train_size))
    test_dataset = Subset(full_dataset, range(train_size, train_size + test_size))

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

    logger.info(
        f"Dataset: {config.dataset.length} total points, "
        f"{train_size} train, {test_size} test, "
        f"{config.dataset.num_examples} examples per point"
    )

    # Build model
    param_dim = full_dataset.param_dim
    model = setup_model(config, param_dim)
    model = model.to(device)

    logger.info("\n" + "=" * 80)
    logger.info("Model Architecture:")
    logger.info("=" * 80)
    logger.info(f"\n{model}")
    logger.info("\n" + "=" * 80)
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"param_dim: {param_dim}, num_examples: {config.dataset.num_examples}")
    logger.info("=" * 80 + "\n")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.epochs
    )

    # WandB
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled:
        logger.info("WandB logging is disabled")
        wandb.init(mode="disabled")
    else:
        logger.info("Initializing WandB...")
        wandb_run_name = config.wandb.name if config.wandb.name else config.get("name", None)
        wandb_run_name = wandb_run_name if wandb_run_name else None

        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=wandb_run_name,
            tags=config.wandb.tags,
            config=OmegaConf.to_container(config, resolve=True),
        )
        wandb.log(
            {
                "model/total_parameters": sum(p.numel() for p in model.parameters()),
                "model/param_dim": param_dim,
                "model/num_examples": config.dataset.num_examples,
            },
            step=0,
        )

    # Training loop
    logger.info(f"Starting training for {config.training.epochs} epochs...")
    for epoch in range(config.training.epochs):
        train_loss = train_epoch(model, stroke, train_dataloader, optimizer, device)
        scheduler.step()

        if epoch % config.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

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

    # Save checkpoint
    model_path = output_dir / "final_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": OmegaConf.to_container(config, resolve=True),
            "final_test_loss": final_test_loss,
            "epoch": config.training.epochs,
            "param_dim": param_dim,
        },
        model_path,
    )
    logger.info(f"Model saved to {model_path}")

    if config.wandb.get("save_model", False):
        wandb.save(str(model_path))
        logger.info("Model uploaded to WandB")

    wandb.finish()
    logger.info(f"Run complete! All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
