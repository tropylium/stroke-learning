import time

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig
from PIL import Image

from src.benchmark.logger import BenchmarkLogger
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

    # Initialize logger
    logger = BenchmarkLogger(config, title=config.get("title", ""))

    # Load the image
    print(f"Loading image from: {config.image_path}")
    image = Image.open(config.image_path)

    # Get the selected model provider from the config
    provider_name = config["benchmark-model"].name

    # Initialize the model using the factory
    print(f"Initializing {provider_name} model ({config['benchmark-model'].model})...")
    model = get_model(provider_name, config["benchmark-model"])

    # Log system message
    logger.add_system_message(config["benchmark-model"].system_prompt)

    # Log user message with image
    logger.add_user_message_with_image(image, image_index=0)

    # Query the model and time it
    print("Querying model...")
    start_time = time.time()
    response = model.query(image)
    end_time = time.time()

    # Calculate and log response time
    response_time = end_time - start_time
    logger.add_stat("llm_response_time_seconds", response_time)
    print(f"Response time: {response_time:.2f} seconds")

    # Log assistant response
    logger.add_assistant_message(response)

    # Print the response
    print("\n" + "="*80)
    print("MODEL RESPONSE:")
    print("="*80)
    print(response)
    print("="*80 + "\n")

    # Finalize logging
    logger.finalize()

if __name__ == "__main__":
    main()
