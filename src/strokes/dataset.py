import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset


class StrokeDataset(Dataset):
    def __init__(self, strokes, images: list[Image.Image]):
        # convert stroke params to tensor, and pil images to tensors
        self.strokes = torch.stack([s.to_tensor() for s in strokes])
        self.transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        self.images = torch.stack([self.transform(i.convert("RGB")) for i in images])

    def __len__(self):
        return len(self.strokes)

    def __getitem__(self, index):
        return self.strokes[index], self.images[index]
