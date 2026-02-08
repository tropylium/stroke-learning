import torch
from PIL import Image
from torch.utils.data import IterableDataset
from torchvision import transforms as T


class StrokeDataset(IterableDataset):
    def __init__(self, strokes, images: list[Image.Image]):
        # convert stroke params to tensor, and pil images to tensors
        self.strokes = torch.stack([s.to_tensor() for s in strokes])
        self.transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        self.images = torch.stack([self.transform(i.convert("RGB")) for i in images])

    def __iter__(self):
        for stroke, image in zip(self.strokes, self.images):
            yield stroke, image

    def __getitem__(self, index):
        return self.strokes[index], self.images[index]