import base64
import io
from abc import ABC, abstractmethod

import pydantic
from PIL import Image


def encode_image_base64(image: Image.Image) -> str:
    """
    Encode a PIL Image to base64 string.
    
    Args:
        image: PIL Image to encode
        
    Returns:
        Base64 encoded string of the image
    """
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class BaseModelConfig(pydantic.BaseModel):
    """Base configuration for all model providers."""
    name: str
    model: str
    system_prompt: str
    max_tokens: int | None = None


class BaseModel(ABC):
    """Abstract base class for all model providers."""
    
    @abstractmethod
    def __init__(self, config: BaseModelConfig):
        """Initialize the model with configuration."""
        pass
    
    @abstractmethod
    def query(self, content: list[dict]) -> str:
        """
        Query the model with mixed content (text and images).
        
        Args:
            content: List of content items, each being either:
                - {"type": "text", "text": "some text"}
                - {"type": "image", "image": PIL.Image}
            
        Returns:
            The model's response as a string
        """
        pass

