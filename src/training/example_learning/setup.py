import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.strokes import StrokeDataset
from src.training.example_learning.naive_transformer import (
    NaiveTransformer, NaiveTransformerConfig)
from src.training.utils import get_image_channels

from .dataset import ExampleLearningDataset, ExampleLearningDatasetConfig


_TEST_SEED_HASH_OFFSET = 999_331


def setup_dataset(
    config: DictConfig,
    logger: logging.Logger,
    device: torch.device = None,
    seed_hash: int = None,
) -> tuple[ExampleLearningDataset, ExampleLearningDataset, ExampleLearningDataset | None]:
    """Load train, test, and (optionally) unseen ExampleLearningDatasets.

    Train and test datasets share the same underlying StrokeDataset objects
    (aliased, no double loading) but use different perm pools via diverged
    seed hashes.

    Stroke directories are resolved in priority order:
      1. config.stroke_datasets (list of dicts with save_dir + metadata) — used when
         non-empty, e.g. when re-running from an enriched saved config.
      2. config.strokes (list of stroke names) — shorthand that maps "name" to
         "data/{name}".

    Args:
        config: Full Hydra config (uses config.strokes / config.stroke_datasets,
                config.dataset, and config.training.{train_size,test_size})
        logger: Logger instance
        device: Device to store underlying StrokeDataset tensors on. Pass the
                training device to avoid transfer overhead.
        seed_hash: Process-level seed offset (e.g. accelerator.process_index).
                   The test dataset uses seed_hash + _TEST_SEED_HASH_OFFSET so
                   its perm pool diverges from training.
    """
    def load_stroke_datasets(cfg: DictConfig) -> list[StrokeDataset]:
        if cfg.stroke_datasets:
            save_dirs = [entry.save_dir for entry in cfg.stroke_datasets]
        else:
            save_dirs = [f"data/{name}" for name in cfg.strokes]

        datasets = []
        for save_dir in save_dirs:
            datasets.append(
                StrokeDataset.load_from_dir(
                    Path(save_dir), logger=logger, device=device
                )
            )
        return datasets

    stroke_datasets = load_stroke_datasets(config)
    unseen_stroke_datasets = (
        load_stroke_datasets(config.unseen) if config.unseen is not None else None
    )

    # Assert all stroke datasets match the image_size and image_type declared in config.dataset
    for i, ds in enumerate(stroke_datasets + (unseen_stroke_datasets or [])):
        assert ds.config.image_size == config.dataset.image_size, (
            f"Stroke dataset {i} image_size {ds.config.image_size} "
            f"!= config.dataset.image_size {config.dataset.image_size}"
        )
        assert ds.config.image_type == config.dataset.image_type, (
            f"Stroke dataset {i} image_type {ds.config.image_type} "
            f"!= config.dataset.image_type {config.dataset.image_type}"
        )

    # Assert model's stroke_param_dim is large enough to accommodate all loaded strokes
    model_param_dim = config.model.stroke_param_dim
    all_stroke_datasets = stroke_datasets + (unseen_stroke_datasets or [])
    for ds in all_stroke_datasets:
        actual_dim = ds.config.stroke.param_dim()
        assert model_param_dim >= actual_dim, (
            f"config.model.stroke_param_dim ({model_param_dim}) is too small for "
            f"stroke '{ds.config.stroke}' which requires param_dim={actual_dim}."
        )

    shared_dataset_kwargs = dict(
        stroke_datasets=stroke_datasets,  # aliased — no double loading
        num_examples=config.dataset.num_examples,
        seed=config.dataset.seed,
        aug_pool_size=config.dataset.aug_pool_size,
    )

    test_seed_hash = (seed_hash if seed_hash is not None else 0) + _TEST_SEED_HASH_OFFSET

    train_dataset = ExampleLearningDataset(
        ExampleLearningDatasetConfig(
            **shared_dataset_kwargs,
            length=config.training.train_size,
        ),
        param_dim=model_param_dim,
        logger=logger,
        seed_hash=seed_hash,
    )
    test_dataset = ExampleLearningDataset(
        ExampleLearningDatasetConfig(
            **shared_dataset_kwargs,
            length=config.training.test_size,
        ),
        param_dim=model_param_dim,
        logger=logger,
        seed_hash=test_seed_hash,
    )

    unseen_dataset = (
        ExampleLearningDataset(
            ExampleLearningDatasetConfig(
                stroke_datasets=unseen_stroke_datasets,
                num_examples=config.dataset.num_examples,
                length=config.unseen.length,
                seed=config.dataset.seed,
                aug_pool_size=config.dataset.aug_pool_size,
            ),
            param_dim=model_param_dim,
            logger=logger,
            seed_hash=seed_hash,
        )
        if unseen_stroke_datasets
        else None
    )

    return train_dataset, test_dataset, unseen_dataset


def setup_model(config: DictConfig) -> NaiveTransformer:
    """Setup NaiveTransformer from Hydra config.

    Args:
        config: Full Hydra config (uses config.model and config.dataset)
    """
    model_config = NaiveTransformerConfig(
        image_size=config.dataset.image_size,
        image_channels=get_image_channels(config.dataset.image_type),
        embedding_dim=config.model.embedding_dim,
        stroke_param_dim=config.model.stroke_param_dim,
        num_examples=config.dataset.num_examples,
        num_conv_layers=config.model.num_conv_layers,
        num_attention_heads=config.model.num_attention_heads,
        num_transformer_layers=config.model.num_transformer_layers,
        feedforward_dim=config.model.feedforward_dim,
        dropout=config.model.get("dropout", 0.1),
    )
    return NaiveTransformer(model_config)


def compute_loss(
    dataset: ExampleLearningDataset,
    predicted_params: torch.Tensor,
    query_params: torch.Tensor,
    stroke_indices: torch.Tensor,
    valid_param_mask: torch.Tensor,
) -> torch.Tensor:

    strokes = dataset.strokes

    loss = torch.tensor(0.0, device=predicted_params.device)
    for stroke_idx in stroke_indices.unique():
        stroke = strokes[stroke_idx]
        stroke_select_mask = stroke_indices == stroke_idx
        valid_stroke_param_mask = valid_param_mask[stroke_select_mask]

        loss += (
            F.mse_loss(
                stroke.canonical_representation(
                    predicted_params[stroke_select_mask][
                        valid_stroke_param_mask
                    ].reshape(-1, stroke.param_dim())
                ),
                stroke.canonical_representation(
                    query_params[stroke_select_mask][valid_stroke_param_mask].reshape(
                        -1, stroke.param_dim()
                    )
                ),
                reduction="mean",
            )
            * stroke_select_mask.sum()
        )
    return loss / stroke_indices.shape[0]


def train_epoch(accelerator, model, dataset, dataloader, optimizer):
    """Train model for one epoch (example learning).

    Dataset yields (stroke_idxs, valid_param_mask, example_images, example_params, query_image, query_params).
    We combine example_images and query_image into the full image sequence that
    NaiveTransformer expects.

    Args:
        model: NaiveTransformer
        dataset: ExampleLearningDataset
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

    for (
        stroke_idxs,
        valid_param_mask,
        example_images,
        example_params,
        query_image,
        query_params,
    ) in dataloader:
        # Concatenate all images: (B, N+1, C, H, W)
        images = torch.cat([example_images, query_image.unsqueeze(1)], dim=1)

        optimizer.zero_grad()
        predicted_params = model(images, example_params)
        loss = compute_loss(
            dataset,
            predicted_params,
            query_params,
            stroke_idxs,
            valid_param_mask,
        )
        accelerator.backward(loss)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    loss = total_loss / num_batches
    loss_tensor = torch.tensor(loss, device=accelerator.device)
    global_loss = accelerator.reduce(loss_tensor, reduction="mean")
    return global_loss.item()


@torch.no_grad()
def evaluate(model, dataset, dataloader, accelerator=None):
    """Evaluate model on a dataset (example learning).

    Args:
        model: NaiveTransformer
        dataset: ExampleLearningDataset
        dataloader: Evaluation dataloader
        device: Training device
        loss_fn: Loss function (default: MSE)

    Returns:
        Average loss over the dataset
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for (
        stroke_idxs,
        valid_param_mask,
        example_images,
        example_params,
        query_image,
        query_params,
    ) in dataloader:
        images = torch.cat([example_images, query_image.unsqueeze(1)], dim=1)
        predicted_params = model(images, example_params)
        loss = compute_loss(
            dataset,
            predicted_params,
            query_params,
            stroke_idxs,
            valid_param_mask,
        )

        total_loss += loss.item()
        num_batches += 1

    loss = total_loss / num_batches
    if accelerator is not None:
        loss_tensor = torch.tensor(loss, device=accelerator.device)
        global_loss = accelerator.reduce(loss_tensor, reduction="mean")
        return global_loss.item()
    return loss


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

    model = setup_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return config, model, checkpoint
