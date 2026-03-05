import logging
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

import wandb
from src.training.example_learning import (
    evaluate,
    setup_dataset,
    setup_model,
    train_epoch,
)
from src.training.utils import get_image_channels, setup_logging, setup_output_dir


@hydra.main(version_base=None, config_path="config", config_name="example_learning")
def main(config: DictConfig) -> None:
    accelerator = Accelerator()
    device = accelerator.device

    if accelerator.is_main_process:
        # Setup output directory and logging
        output_dir = setup_output_dir("example_learning", config.get("name", ""))
        setup_logging(output_dir)
    else:
        # disable logging for non-main processes
        logging.getLogger().handlers = [logging.NullHandler()]
        output_dir = None

    logger = logging.getLogger(__name__)
    logger.info(f"Output directory: {output_dir}")
    accelerator.wait_for_everyone()

    # Build dataset
    logger.info("Setting up dataset...")
    logger.info(f"Storing underlying StrokeDataset tensors on {device}")
    full_dataset = setup_dataset(config, logger, device=device)
    stroke = full_dataset.config.stroke_datasets[0].config.stroke
    sd_config = full_dataset.config.stroke_datasets[0].config
    image_size = sd_config.image_size
    image_channels = get_image_channels(sd_config.image_type)

    if accelerator.is_main_process:
        config_path = output_dir / "config.yaml"
        config_dict = OmegaConf.to_container(config, resolve=True)
        config_dict["stroke_datasets"] = [
            sd.config.to_dict() for sd in full_dataset.config.stroke_datasets
        ]
        OmegaConf.save(OmegaConf.create(config_dict), config_path)
        logger.info(f"Config saved to {config_path}")

    train_size = config.training.train_size
    test_size = config.training.test_size
    assert train_size + test_size <= config.dataset.length, (
        f"train_size ({train_size}) + test_size ({test_size}) "
        f"exceeds dataset length ({config.dataset.length})"
    )

    train_dataset = Subset(full_dataset, range(train_size))
    test_dataset = Subset(full_dataset, range(train_size, train_size + test_size))

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
    )

    logger.info(
        f"Dataset: {config.dataset.length} total points, "
        f"{train_size} train, {test_size} test, "
        f"{config.dataset.num_examples} examples per point"
    )

    # Build model
    param_dim = full_dataset.param_dim
    model = setup_model(config, param_dim, image_size, image_channels)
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

    if config.training.warmup is not None:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=config.training.warmup.start_factor,
            end_factor=1.0,
            total_iters=config.training.warmup.epochs,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.epochs - config.training.warmup.epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[config.training.warmup.epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.epochs
        )

    # WandB
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled or not accelerator.is_main_process:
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
    model, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, test_dataloader
    )
    for epoch in range(config.training.epochs):
        train_loss = train_epoch(
            accelerator, model, stroke, train_dataloader, optimizer
        )
        scheduler.step()

        if epoch % config.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

        if epoch % config.wandb.test_interval == 0:
            test_loss = evaluate(
                model, stroke, test_dataloader, accelerator=accelerator
            )
            wandb.log({"test_loss": test_loss}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Test Loss: {test_loss:.6f}"
            )

    # Final evaluation
    logger.info("Running final evaluation...")
    final_test_loss = evaluate(model, stroke, test_dataloader, accelerator=accelerator)
    wandb.log({"final_test_loss": final_test_loss}, step=config.training.epochs)
    logger.info(f"Final Test Loss: {final_test_loss:.6f}")

    # Save checkpoint
    if accelerator.is_main_process:
        model_path = output_dir / "final_model.pt"
        torch.save(
            {
                "model_state_dict": accelerator.unwrap_model(model).state_dict(),
                "config": OmegaConf.to_container(config, resolve=True),
                "final_test_loss": final_test_loss,
                "epoch": config.training.epochs,
                "param_dim": param_dim,
                "image_size": image_size,
                "image_channels": image_channels,
            },
            model_path,
        )
        logger.info(f"Model saved to {model_path}")

        if config.wandb.get("save_model", False):
            wandb.save(str(model_path))
            logger.info("Model uploaded to WandB")

    wandb.finish()
    logger.info(f"Run complete! All outputs saved to: {output_dir}")

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
