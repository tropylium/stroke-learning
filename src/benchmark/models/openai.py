import os

import openai
from PIL import Image

from .base import BaseModel, BaseModelConfig, encode_image_base64


def image_to_oai_message(image: Image.Image) -> dict:
    """Convert PIL Image to OpenAI message format."""
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{encode_image_base64(image)}"
        }
    }


class OpenAIConfig(BaseModelConfig):
    """Configuration for OpenAI models."""

    reasoning_effort: str | None = None
    max_completion_tokens: int | None = None


class OpenAIModel(BaseModel):
    """OpenAI model wrapper for image analysis."""

    def __init__(self, config: OpenAIConfig):
        """Initialize the OpenAI model with API key from environment."""
        self.config = config
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        self.client = openai.OpenAI(api_key=api_key)

    def query(self, content: list[dict]) -> str:
        """
        Send mixed content to the OpenAI API with the configured system prompt.
        
        Args:
            content: List of content items with "type" and data
            
        Returns:
            The model's response as a string
        """
        # Convert content to OpenAI format
        user_content = []
        for item in content:
            if item["type"] == "text":
                user_content.append({
                    "type": "text",
                    "text": item["text"]
                })
            elif item["type"] == "image":
                user_content.append(image_to_oai_message(item["image"]))
        
        # Prepare the messages
        messages = [
            {
                "role": "system",
                "content": self.config.system_prompt
            },
            {
                "role": "user",
                "content": user_content
            }
        ]

        # Prepare API call parameters
        api_params = {
            "model": self.config.model,
            "messages": messages,
        }

        # Add optional parameters if configured
        if self.config.max_completion_tokens is not None:
            api_params["max_completion_tokens"] = self.config.max_completion_tokens

        if self.config.reasoning_effort is not None:
            api_params["reasoning_effort"] = self.config.reasoning_effort

        # Make the API call
        response = self.client.chat.completions.create(**api_params)

        return response.choices[0].message.content
