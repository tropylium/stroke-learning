import torch
from PIL import Image
from torch.utils.data import Dataset

from src.strokes.utils import pil_to_tensor


class StrokeDataset(Dataset):

    def __init__(
        self, params, images: list[Image.Image], stroke, image_type: str = "RGB"
    ):
        """
        Create a dataset of stroke parameters and their rendered images.

        Args:
            params: List of stroke parameter objects
            images: List of PIL images
            stroke: Stroke instance (used for params_to_tensor conversion)
            image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)
        """
        # Convert stroke params to tensor using the stroke's method
        self.strokes = stroke.params_to_tensor(params)
        self.images = torch.stack([pil_to_tensor(img, image_type) for img in images])

    def __len__(self):
        return len(self.strokes)

    def __getitem__(self, index):
        return self.strokes[index], self.images[index]
