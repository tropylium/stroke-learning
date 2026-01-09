import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig
from PIL import Image

from src.benchmark.models import get_model


@hydra.main(version_base=None, config_path="config", config_name="benchmark")
def main(config: DictConfig) -> None:
    """
    Main entry point for the benchmark with hydra configuration.
    """
    # Load environment variables from .env file
    load_dotenv()

    # Validate that image_path is provided
    if config.image_path is None:
        raise ValueError(
            "image_path must be provided. "
            "Usage: python benchmark.py image_path=/path/to/image.png"
        )

    # Load the image
    print(f"Loading image from: {config.image_path}")
    image = Image.open(config.image_path)

    # Get the selected model provider from the config
    provider_name = config["benchmark-model"].name

    # Initialize the model using the factory
    print(f"Initializing {provider_name} model ({config['benchmark-model'].model})...")
    model = get_model(provider_name, config["benchmark-model"])

    # Query the model
    print("Querying model...")
    response = model.query(image)

    # Print the response
    print("\n" + "="*80)
    print("MODEL RESPONSE:")
    print("="*80)
    print(response)
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
