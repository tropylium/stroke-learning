import time

import hydra
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig
from PIL import Image

from src.benchmark.criterion import compute_mse, crop_to_square
from src.benchmark.examples import (
    create_example_grid,
    format_examples_as_text,
    generate_examples,
)
from src.benchmark.logger import BenchmarkLogger
from src.benchmark.models import get_model
from src.benchmark.parser import parse_stroke_params, render_parsed_strokes
from src.strokes.registry import get_stroke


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

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load stroke class from config
    stroke_name = config.stroke
    print(f"Loading stroke: {stroke_name}")
    stroke = get_stroke(stroke_name)

    # Generate examples
    num_examples = config.num_examples
    canvas_size = config.canvas_size
    seed = config.get("seed", 0)
    print(
        f"Generating {num_examples} examples with canvas size {canvas_size} (seed={seed})..."
    )
    examples = generate_examples(stroke, num_examples, canvas_size, device, seed=seed)

    # Create example grid and format parameters as text
    print("Creating example grid...")
    example_grid = create_example_grid(examples, stroke, canvas_size)
    example_params_text = format_examples_as_text(examples)

    # Load target image
    print(f"Loading target image from: {config.image_path}")
    target_image = Image.open(config.image_path)

    # Strip alpha channel if present (convert RGBA to RGB)
    if target_image.mode == "RGBA":
        print("Converting RGBA to RGB...")
        # Create a black background (same as blank canvas)
        background = Image.new("RGB", target_image.size, (0, 0, 0))
        # Paste the image using alpha channel as mask
        background.paste(target_image, mask=target_image.split()[3])
        target_image = background
    elif target_image.mode != "RGB":
        # Convert any other mode to RGB
        print(f"Converting {target_image.mode} to RGB...")
        target_image = target_image.convert("RGB")

    # Crop to square first (ensures graceful resizing)
    print("Cropping target image to square...")
    target_image = crop_to_square(target_image)

    # Resize target to match canvas size
    target_image = target_image.resize(
        (canvas_size, canvas_size), Image.Resampling.LANCZOS
    )

    # Compute baseline MSE (target vs blank canvas)
    print("Computing baseline MSE (target vs blank canvas)...")
    blank_canvas = Image.new("RGB", (canvas_size, canvas_size), color="white")
    mse_baseline = compute_mse(target_image, blank_canvas)
    logger.add_stat("mse_baseline", float(mse_baseline))
    print(f"Baseline MSE: {mse_baseline:.6f}")

    # Get the selected model provider from the config
    provider_name = config["benchmark-model"].name

    # Initialize the model using the factory
    print(f"Initializing {provider_name} model ({config['benchmark-model'].model})...")
    model = get_model(provider_name, config["benchmark-model"])

    # Log system message
    logger.add_system_message(config["benchmark-model"].system_prompt)

    # Build user message with examples and target
    param_dim = stroke.param_dim
    max_strokes = config.max_strokes

    prompt_text = f"Here are example stroke parameters and their rendered outputs. Each stroke has {param_dim} parameters:\n\n{example_params_text}\n\nThe rendered outputs are shown in the grid below, corresponding to the examples in left-to-right, top-to-bottom reading order."
    target_text = f"Now, replicate this target image using the stroke tool. You may use up to {max_strokes} strokes. You may explain your reasoning for the stroke parameters you use, but make sure the stroke parameters are at the end of your response in a new line."

    user_content = [
        {"type": "text", "text": prompt_text},
        {"type": "image", "image": example_grid, "name": "examples"},
        {"type": "text", "text": target_text},
        {"type": "image", "image": target_image, "name": "target"},
    ]
    logger.add_user_message_with_content(user_content)

    # Prepare content for model query (without 'name' field)
    model_content = [
        {"type": "text", "text": prompt_text},
        {"type": "image", "image": example_grid},
        {"type": "text", "text": target_text},
        {"type": "image", "image": target_image},
    ]

    # Query the model and time it
    print("Querying model...")
    start_time = time.time()
    response = model.query(model_content)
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

    # Parse the response
    print("Parsing stroke parameters...")
    parsed_params, parse_error = parse_stroke_params(response, stroke.param_dim)

    if parsed_params is not None:
        print(f"Successfully parsed {parsed_params.shape[0]} strokes")
        logger.add_stat("num_strokes_generated", int(parsed_params.shape[0]))
        logger.add_stat("parse_success", True)

        # Save parsed parameters
        params_path = logger.output_dir / "parsed_params.txt"
        with open(params_path, "w") as f:
            f.write(response)

        # Render LLM's output
        print("Rendering LLM output...")
        try:
            llm_output = render_parsed_strokes(
                parsed_params, stroke, canvas_size, device
            )
            logger.save_image(llm_output, "llm_output")
            print("LLM output rendered successfully")

            # Compute MSE between target and rendered output
            print("Computing MSE...")
            mse = compute_mse(target_image, llm_output)
            logger.add_stat("mse", float(mse))

            # Compute improvement over baseline
            improvement = mse_baseline - mse
            improvement_pct = (
                (improvement / mse_baseline) * 100 if mse_baseline > 0 else 0
            )
            logger.add_stat("mse_improvement", float(improvement))
            logger.add_stat("mse_improvement_percent", float(improvement_pct))

            print(f"MSE: {mse:.6f}")
            print(f"Baseline MSE: {mse_baseline:.6f}")
            print(f"Improvement: {improvement:.6f} ({improvement_pct:.2f}%)")

        except Exception as e:
            print(f"Error rendering LLM output: {e}")
            logger.add_stat("render_error", str(e))
    else:
        print(f"Failed to parse response: {parse_error}")
        logger.add_stat("num_strokes_generated", 0)
        logger.add_stat("parse_success", False)
        logger.add_stat("parse_error", parse_error)

    # Finalize logging
    logger.finalize()

if __name__ == "__main__":
    main()
