import os

import anthropic
from PIL import Image

from .base import BaseModel, BaseModelConfig, encode_image_base64


class AnthropicConfig(BaseModelConfig):
    """Configuration for Anthropic models."""
    pass


class AnthropicModel(BaseModel):
    """Anthropic model wrapper for image analysis."""
    
    def __init__(self, config: AnthropicConfig):
        """Initialize the Anthropic model with API key from environment."""
        self.config = config
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def query(self, content: list[dict]) -> str:
        """
        Send mixed content to the Anthropic API with the configured system prompt.
        
        Args:
            content: List of content items with "type" and data
            
        Returns:
            The model's response as a string
        """
        # Convert content to Anthropic format
        message_content = []
        for item in content:
            if item["type"] == "text":
                message_content.append({
                    "type": "text",
                    "text": item["text"]
                })
            elif item["type"] == "image":
                message_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": encode_image_base64(item["image"]),
                    },
                })
        
        # Prepare API call parameters
        api_params = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens or 1024,  # Anthropic requires max_tokens
            "system": self.config.system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": message_content
                }
            ]
        }
        
        # Make the API call
        response = self.client.messages.create(**api_params)
        
        # Extract text from response
        return response.content[0].text

