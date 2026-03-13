import logging

import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import TorchDynamoPlugin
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


def get_current_phase(
    epoch: int, phases: list[DictConfig]
) -> tuple[int, int, DictConfig]:
    for i, phase in enumerate(phases):
        prior_sum = sum(phase.epochs for phase in phases[:i])
        if epoch < prior_sum + phase.epochs:
            return i, epoch - prior_sum, phase
    return len(phases) - 1, epoch - sum(phase.epochs for phase in phases), phases[-1]


@hydra.main(version_base=None, config_path="config", config_name="example_learning")
def main(config: DictConfig) -> None:
    accelerator = Accelerator(
        dynamo_plugin=(
            TorchDynamoPlugin(backend="inductor", mode="default")
            if config.training.compile
            else None
        ),
    )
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
    full_dataset, unseen_dataset = setup_dataset(
        config, logger, device=device, seed_hash=accelerator.process_index
    )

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
    assert train_size + test_size == config.dataset.length, (
        f"train_size ({train_size}) + test_size ({test_size}) "
        f"must equal dataset length ({config.dataset.length})"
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
    unseen_dataloader = (
        DataLoader(
            unseen_dataset,
            batch_size=config.training.batch_size,
        )
        if unseen_dataset
        else None
    )

    logger.info(
        f"Dataset: {config.dataset.length} total points, "
        f"{train_size} train, {test_size} test, "
        f"{config.dataset.num_examples} examples per point"
    )

    # Build model
    model = setup_model(config)
    model = model.to(device)

    logger.info("\n" + "=" * 80)
    logger.info("Model Architecture:")
    logger.info("=" * 80)
    logger.info(f"\n{model}")
    logger.info("\n" + "=" * 80)
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(
        f"param_dim: {config.model.stroke_param_dim}, num_examples: {config.dataset.num_examples}"
    )
    logger.info("=" * 80 + "\n")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    # Setup phases
    phases = config.training.phases
    assert config.training.epochs == sum(phase.epochs for phase in phases), (
        f"total epochs ({config.training.epochs}) must equal sum of phase epochs "
        f"({sum(phase.epochs for phase in phases)})"
    )
    schedulers = []
    milestones = []
    running_sum = 0
    for phase in phases:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=phase.warmup.start_factor,
            end_factor=1.0,
            total_iters=phase.warmup.epochs,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=phase.epochs - phase.warmup.epochs
        )
        schedulers.extend([warmup_scheduler, cosine_scheduler])
        milestones.extend([running_sum, running_sum + phase.warmup.epochs])
        running_sum += phase.epochs

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=schedulers,
        milestones=milestones[1:],  # sequentialLR requires excluding milestone at 0
    )

    # WandB
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled or not accelerator.is_main_process:
        logger.info("WandB logging is disabled")
        wandb.init(mode="disabled")
    else:
        logger.info("Initializing WandB...")
        wandb_run_name = (
            config.wandb.name if config.wandb.name else config.get("name", None)
        )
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
                "model/param_dim": config.model.stroke_param_dim,
                "model/num_examples": config.dataset.num_examples,
            },
            step=0,
        )

    # Training loop
    logger.info(f"Starting training for {config.training.epochs} epochs...")
    model, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, test_dataloader
    )
    if unseen_dataloader is not None:
        unseen_dataloader = accelerator.prepare(unseen_dataloader)

    checkpoint_frequency = config.training.get("checkpoint_frequency", None)
    if checkpoint_frequency is not None:
        assert checkpoint_frequency % config.wandb.test_interval == 0, (
            f"checkpoint_frequency ({checkpoint_frequency}) must be a multiple of "
            f"test_interval ({config.wandb.test_interval})"
        )

    for epoch in range(config.training.epochs):
        phase_idx, phase_progress, current_phase = get_current_phase(epoch, phases)
        ramp_aug_epochs = current_phase.get("ramp_aug_epochs", None)
        if (
            current_phase.apply_aug
            and ramp_aug_epochs
            and phase_progress < ramp_aug_epochs
        ):
            max_perm_count = (
                int(
                    (phase_progress + 1)
                    / ramp_aug_epochs
                    * (full_dataset.param_dim - 2)
                )
                + 2
            )
        else:
            if not current_phase.apply_aug:
                max_perm_count = 0
            else:
                max_perm_count = full_dataset.param_dim

        full_dataset.update_state(
            epoch=epoch,
            apply_augmentation=current_phase.apply_aug,
            max_perm_count=max_perm_count,
        )
        if unseen_dataset is not None:
            unseen_dataset.update_state(
                epoch=epoch,
                apply_augmentation=current_phase.apply_aug,
                max_perm_count=max_perm_count,
            )

        train_loss = train_epoch(
            accelerator, model, full_dataset, train_dataloader, optimizer
        )
        scheduler.step()

        if epoch % config.wandb.log_interval == 0:
            wandb.log(
                {
                    "train_loss": train_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "phase": current_phase.name,
                    "phase_idx": phase_idx,
                    "max_perm_count": max_perm_count,
                },
                step=epoch,
            )
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Train Loss: {train_loss:.6f}"
            )

        test_loss = None
        if epoch % config.wandb.test_interval == 0:
            test_loss = evaluate(
                model, full_dataset, test_dataloader, accelerator=accelerator
            )
            wandb.log({"test_loss": test_loss}, step=epoch)
            logger.info(
                f"Epoch {epoch+1}/{config.training.epochs} - Test Loss: {test_loss:.6f}"
            )
            if unseen_dataset is not None:
                unseen_loss = evaluate(
                    model, unseen_dataset, unseen_dataloader, accelerator=accelerator
                )
                wandb.log({"unseen_loss": unseen_loss}, step=epoch)
                logger.info(
                    f"Epoch {epoch+1}/{config.training.epochs} - Unseen Loss: {unseen_loss:.6f}"
                )

        if accelerator.is_main_process and checkpoint_frequency is not None:
            if epoch % checkpoint_frequency == 0:
                checkpoint_path = output_dir / f"checkpoint_{epoch:04d}.pt"
                torch.save(
                    {
                        "model_state_dict": accelerator.unwrap_model(
                            model
                        ).state_dict(),
                        "config": OmegaConf.to_container(config, resolve=True),
                        "epoch": epoch,
                        "test_loss": test_loss,
                    },
                    checkpoint_path,
                )
                logger.info(f"Checkpoint saved to {checkpoint_path}")

    # Final evaluation
    logger.info("Running final evaluation...")
    final_test_loss = evaluate(
        model, full_dataset, test_dataloader, accelerator=accelerator
    )
    wandb.log({"final_test_loss": final_test_loss}, step=config.training.epochs)
    logger.info(f"Final Test Loss: {final_test_loss:.6f}")

    if unseen_dataloader is not None:
        final_unseen_loss = evaluate(
            model, unseen_dataset, unseen_dataloader, accelerator=accelerator
        )
        wandb.log({"final_unseen_loss": final_unseen_loss}, step=config.training.epochs)
        logger.info(f"Final Unseen Loss: {final_unseen_loss:.6f}")

    # Save checkpoint
    if accelerator.is_main_process:
        model_path = output_dir / "final_model.pt"
        torch.save(
            {
                "model_state_dict": accelerator.unwrap_model(model).state_dict(),
                "config": OmegaConf.to_container(config, resolve=True),
                "final_test_loss": final_test_loss,
                "epoch": config.training.epochs,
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
