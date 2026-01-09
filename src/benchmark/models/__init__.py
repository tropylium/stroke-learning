"""Model factory for benchmark models."""

from .anthropic import AnthropicConfig, AnthropicModel
from .base import BaseModel
from .openai import OpenAIConfig, OpenAIModel

# Registry mapping provider names to their config and model classes
MODEL_REGISTRY = {
    "openai": {
        "config_class": OpenAIConfig,
        "model_class": OpenAIModel,
    },
    "anthropic": {
        "config_class": AnthropicConfig,
        "model_class": AnthropicModel,
    },
}


def get_model(provider_name: str, config_dict: dict) -> BaseModel:
    """
    Factory function to create a model instance based on provider name.
    
    Args:
        provider_name: Name of the provider (e.g., "openai", "anthropic")
        config_dict: Configuration dictionary for the model
        
    Returns:
        Instantiated model object
        
    Raises:
        ValueError: If provider_name is not recognized
    """
    if provider_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model provider: {provider_name}. "
            f"Available providers: {available}"
        )
    
    registry_entry = MODEL_REGISTRY[provider_name]
    config_class = registry_entry["config_class"]
    model_class = registry_entry["model_class"]
    
    # Instantiate config and model
    config = config_class(**config_dict)
    model = model_class(config)
    
    return model


__all__ = ["get_model", "BaseModel"]

