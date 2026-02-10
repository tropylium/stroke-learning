import torch
from PIL import Image
from torch.utils.data import Dataset

from src.strokes.utils import pil_to_tensor


class StrokeDataset(Dataset):

    def __init__(self, strokes, images: list[Image.Image], image_type: str = "RGB"):
        """
        Create a dataset of stroke parameters and their rendered images.

        Args:
            strokes: List of stroke parameter objects
            images: List of PIL images
            image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)
        """
        # convert stroke params to tensor, and pil images to tensors
        self.strokes = torch.stack([s.to_tensor() for s in strokes])
        self.images = torch.stack([pil_to_tensor(img, image_type) for img in images])

    def __len__(self):
        return len(self.strokes)

    def __getitem__(self, index):
        return self.strokes[index], self.images[index]
