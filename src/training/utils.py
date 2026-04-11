"""General training utilities shared across tasks."""

import logging
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.utils as vutils

import wandb


def get_image_channels(image_type: str) -> int:
    """
    Get number of channels for an image type.
    
    Args:
        image_type: Either "RGB" or "RGBA"
    
    Returns:
        Number of channels (3 for RGB, 4 for RGBA)
    
    Raises:
        ValueError: If image_type is not "RGB" or "RGBA"
    """
    if image_type == "RGB":
        return 3
    elif image_type == "RGBA":
        return 4
    else:
        raise ValueError(f"image_type must be 'RGB' or 'RGBA', got '{image_type}'")


def setup_logging(output_dir: Path) -> None:
    """
    Setup logging to file and console.
    
    Args:
        output_dir: Directory where training.log will be saved
    """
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


def setup_output_dir(task_name: str, run_name: str = "") -> Path:
    """
    Create output directory with timestamp and optional name.
    
    Args:
        task_name: Name of the task (e.g., "stroke_rendering", "inverse_rendering")
        run_name: Optional run name to append to directory
    
    Returns:
        Path to created output directory
        
    Example:
        output_dir = setup_output_dir("stroke_rendering", "my_experiment")
        # Creates: output/stroke_rendering/2026-02-11--14-30-00_my_experiment/
    """
    timestamp = datetime.now().strftime("%Y-%m-%d--%H-%M-%S")
    name = run_name if run_name else "untitled"
    dir_name = f"{timestamp}_{name}"
    output_dir = Path("output") / task_name / dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def train_epoch(model, dataloader, optimizer, device, loss_fn=F.mse_loss):
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device (cpu or cuda)
        loss_fn: Loss function (default: MSE)
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, dataloader, device, loss_fn=F.mse_loss, vis_batch_size=None):
    """
    Evaluate model on a dataset.

    Args:
        model: PyTorch model
        dataloader: Evaluation dataloader
        device: Device (cpu or cuda)
        loss_fn: Loss function (default: MSE)
        vis_batch_size: If set, produce an interleaved (target | predicted) wandb
            image grid from the last batch. Assumes batch_size >= vis_batch_size.

    Returns:
        avg_loss if vis_batch_size is None, else (avg_loss, wandb.Image | None)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    last_targets = last_preds = None

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        total_loss += loss.item()
        num_batches += 1
        last_targets, last_preds = targets, outputs

    avg_loss = total_loss / num_batches

    if vis_batch_size is None:
        return avg_loss

    n = min(vis_batch_size, last_targets.shape[0])
    targets_vis = last_targets[:n].cpu().clamp(0, 1)
    preds_vis = last_preds[:n].cpu().clamp(0, 1)
    interleaved = torch.stack([targets_vis, preds_vis], dim=1).reshape(2 * n, *targets_vis.shape[1:])
    grid = vutils.make_grid(interleaved, nrow=2, padding=2)
    grid_np = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return avg_loss, wandb.Image(grid_np, caption="left=target  right=pred")


def partial_shuffle(
    tensor: torch.Tensor,
    generator: torch.Generator,
    dim: int = 0,
    shuffle_count: int = None,
) -> torch.Tensor:
    """
    Partially shuffle a tensor along a given dimension.

    Selects shuffle_count positions uniformly at random along `dim`, permutes
    them among themselves, and leaves the remaining positions untouched.
    When shuffle_count equals the size of `dim`, this is a full shuffle.

    Args:
        tensor: Tensor to shuffle. Not modified in place.
        generator: RNG used for reproducibility.
        dim: Dimension along which to shuffle (default: 0).
        shuffle_count: Number of positions to permute. Defaults to full shuffle
                       (all positions along `dim`).

    Returns:
        New tensor with the same shape as `tensor`, with shuffle_count positions
        along `dim` permuted in place.
    """
    n = tensor.shape[dim]
    if shuffle_count is None:
        shuffle_count = n

    device = tensor.device

    # Select which positions to permute: shuffle a bool mask of shape (n,)
    # with shuffle_count True values, then randomly place those True values
    selector = torch.zeros(n, dtype=torch.bool)
    selector[:shuffle_count] = True
    selector = selector[torch.randperm(n, generator=generator)]

    # Permute the selected positions among themselves
    perm = torch.randperm(shuffle_count, generator=generator)

    # Move index tensors to the same device as the input tensor before use
    selected_indices = selector.nonzero(as_tuple=True)[0].to(device)  # (shuffle_count,)
    perm = perm.to(device)

    # Use index_select / index_copy for generality across arbitrary dims
    selected_values = torch.index_select(
        tensor, dim, selected_indices
    )  # (..., shuffle_count, ...)
    permuted_values = torch.index_select(
        selected_values, dim, perm
    )  # same shape, permuted order

    return torch.index_copy(tensor, dim, selected_indices, permuted_values)
