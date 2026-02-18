"""General training utilities shared across tasks."""

import logging
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F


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
        # Move data to device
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
def evaluate(model, dataloader, device, loss_fn=F.mse_loss):
    """
    Evaluate model on a dataset.
    
    Args:
        model: PyTorch model
        dataloader: Evaluation dataloader
        device: Device (cpu or cuda)
        loss_fn: Loss function (default: MSE)
    
    Returns:
        Average loss over the dataset
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches
