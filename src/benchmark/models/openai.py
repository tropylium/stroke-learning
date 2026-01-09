import base64
import io
import os

import openai
import pydantic
from PIL import Image


def encode_image_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def image_to_oai_message(image: Image.Image) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{encode_image_base64(image)}"
        }
    }

class OpenAIConfig(pydantic.BaseModel):
    name: str
    model: str
    system_prompt: str
    reasoning_effort: str | None = None
    max_completion_tokens: int | None = None


class OpenAIModel:
    """OpenAI model wrapper for image analysis."""
    
    def __init__(self, config: OpenAIConfig):
        """Initialize the OpenAI model with API key from environment."""
        self.config = config
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        self.client = openai.OpenAI(api_key=api_key)
    
    def query(self, image: Image.Image) -> str:
        """
        Send an image to the OpenAI API with the configured system prompt.
        
        Args:
            image: PIL Image to analyze
            
        Returns:
            The model's response as a string
        """
        # Prepare the messages
        messages = [
            {
                "role": "system",
                "content": self.config.system_prompt
            },
            {
                "role": "user",
                "content": [
                    image_to_oai_message(image)
                ]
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