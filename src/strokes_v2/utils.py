import io
from pathlib import Path
from typing import Any

import drawsvg
import torch
import torchvision.transforms.v2 as T
from PIL import Image

_HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"


def drawsvg_to_pil(drawing: drawsvg.Drawing) -> Image.Image:
    buff = io.BytesIO()
    drawing.save_png(buff)
    buff.seek(0)
    return Image.open(buff)


def stroke_to_pil(stroke, params, canvas_size: int) -> Image.Image:
    """
    Render a single stroke to a PIL Image.

    Args:
        stroke: Stroke instance (used for drawing)
        params: StrokeParams instance to render
        canvas_size: Size of the canvas (height and width)

    Returns:
        PIL Image of the rendered stroke
    """
    d = drawsvg.Drawing(canvas_size, canvas_size, origin=(0, 0))
    stroke.draw(d, params)
    return drawsvg_to_pil(d)

# Create transform once at module level for reuse across all conversions
_IMAGE_TRANSFORM = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
def pil_to_tensor(image: Image.Image, image_type: str = "RGB") -> torch.Tensor:
    """
    Convert PIL image to PyTorch tensor with specified number of channels.

    Args:
        image: PIL Image to convert
        image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)

    Returns:
        torch.Tensor: Shape (C, H, W) with values in [0, 1]
    """
    if image_type not in ["RGB", "RGBA"]:
        raise ValueError(f"image_type must be 'RGB' or 'RGBA', got {image_type}")

    # Convert image to the desired mode
    image = image.convert(image_type)

    # Use the pre-created transform (more efficient than creating it every time)
    return _IMAGE_TRANSFORM(image)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert PyTorch tensor to PIL image.

    Args:
        tensor: Shape (C, H, W) or (H, W, C) with values in [0, 1]
                C can be 1 (grayscale), 3 (RGB), or 4 (RGBA)

    Returns:
        PIL.Image: Image in appropriate mode (L, RGB, or RGBA)
    """
    # Ensure tensor is on CPU and detached
    tensor = tensor.detach().cpu()

    # Handle different input shapes
    if tensor.dim() == 2:
        # (H, W) - add channel dimension
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() == 3:
        # Check if it's (H, W, C) and convert to (C, H, W)
        if tensor.shape[2] in [1, 3, 4] and tensor.shape[0] not in [1, 3, 4]:
            tensor = tensor.permute(2, 0, 1)
    else:
        raise ValueError(f"Expected tensor with 2 or 3 dimensions, got {tensor.dim()}")

    # Clamp values to [0, 1] range
    tensor = torch.clamp(tensor, 0, 1)

    # Convert to [0, 255] range
    tensor = (tensor * 255).to(torch.uint8)

    # Permute to (H, W, C)
    if tensor.shape[0] in [1, 3, 4]:
        tensor = tensor.permute(1, 2, 0)

    # Convert to numpy array and squeeze if single channel
    img_array = tensor.numpy()
    if img_array.shape[2] == 1:
        img_array = img_array.squeeze(2)

    # Create PIL image with appropriate mode
    if len(img_array.shape) == 2 or img_array.shape[2] == 1:
        mode = "L"  # Grayscale
    elif img_array.shape[2] == 3:
        mode = "RGB"
    elif img_array.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError(f"Unexpected number of channels: {img_array.shape[2]}")

    return Image.fromarray(img_array, mode=mode)


def load_autoencoder(model_id: str, **kwargs) -> Any:
    """Load a pretrained AutoencoderKL from the local HuggingFace cache.

    Uses the standard ``~/.cache/huggingface/hub`` cache directory so callers
    never have to redeclare it. Pass ``local_files_only=False`` on the first
    run to allow the initial download; subsequent calls default to
    ``local_files_only=True`` to avoid unnecessary network round-trips.

    The model is returned in eval mode on CPU. Move to device and freeze as
    needed at the call site.

    Args:
        model_id: HuggingFace model identifier, e.g. ``"stabilityai/sd-vae-ft-mse"``.
        **kwargs: Forwarded to ``AutoencoderKL.from_pretrained()``.
                  Use ``local_files_only=False`` for the first download.

    Returns:
        ``AutoencoderKL`` in eval mode on CPU.
    """
    from diffusers.models import AutoencoderKL  # lazy import — keeps diffusers optional

    kwargs.setdefault("local_files_only", True)
    vae = AutoencoderKL.from_pretrained(model_id, cache_dir=_HF_CACHE_DIR, **kwargs)
    return vae.eval()


def vae_encode_rgba(
    vae: Any,
    rgba: torch.Tensor,
    deterministic: bool = True,
) -> torch.Tensor:
    """Composite RGBA onto a white background and encode to a scaled VAE latent.

    Args:
        vae:           AutoencoderKL (or compatible) in eval mode.
        rgba:          (B, 4, H, W) float tensor in [0, 1].
        deterministic: Use the distribution mode (True) for reproducible latents,
                       or sample (False) for stochastic encoding.

    Returns:
        (B, 4, H//8, W//8) scaled latent tensor.
    """
    alpha = rgba[:, 3:4]
    rgb = rgba[:, :3] * alpha + (1.0 - alpha)  # composite onto white background
    vae_input = rgb * 2.0 - 1.0                # normalize to [-1, 1]
    dist = vae.encode(vae_input).latent_dist
    latent = dist.mode() if deterministic else dist.sample()
    return latent * vae.config.scaling_factor


def vae_decode(vae: Any, latent: torch.Tensor) -> torch.Tensor:
    """Decode a scaled VAE latent to an RGB image tensor.

    Args:
        vae:    AutoencoderKL (or compatible) in eval mode.
        latent: (B, 4, H//8, W//8) scaled latent tensor.

    Returns:
        (B, 3, H, W) float tensor in [0, 1].
    """
    decoded = vae.decode(latent / vae.config.scaling_factor).sample
    return ((decoded + 1.0) / 2.0).clamp(0.0, 1.0)