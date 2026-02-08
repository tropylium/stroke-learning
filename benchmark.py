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

    # Get list of image paths (support both single and multiple images)
    if config.get("image_paths") is not None:
        # Multiple images provided
        image_paths = list(config.image_paths)
    elif config.get("image_path") is not None:
        # Single image provided, convert to list
        image_paths = [config.image_path]
    else:
        raise ValueError(
            "Either image_path or image_paths must be provided. "
            "Usage: python benchmark.py image_path=/path/to/image.png "
            "or image_paths=[/path/img1.png,/path/img2.png]"
        )

    print(f"Processing {len(image_paths)} image(s)...")

    # Initialize logger
    logger = BenchmarkLogger(config, title=config.get("title", ""))

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load stroke params class and generator from config
    stroke_name = config.stroke
    print(f"Loading stroke: {stroke_name}")
    stroke_registry = get_stroke(stroke_name)
    params_class = stroke_registry.Params
    generator = stroke_registry.Generator()

    # Generate examples
    num_examples = config.num_examples
    canvas_size = config.canvas_size
    seed = config.get("seed", 0)
    print(
        f"Generating {num_examples} examples with canvas size {canvas_size} (seed={seed})..."
    )

    # Create RNG for reproducible parameter generation
    rng = torch.Generator()
    rng.manual_seed(seed)

    examples = generate_examples(generator, num_examples, canvas_size, rng)

    # Create example grid and format parameters as text
    print("Creating example grid...")
    example_grid = create_example_grid(examples, canvas_size)
    example_params_text = format_examples_as_text(examples)

    # Get the selected model provider from the config
    provider_name = config["benchmark-model"].name

    # Initialize the model using the factory
    print(f"Initializing {provider_name} model ({config['benchmark-model'].model})...")
    model = get_model(provider_name, config["benchmark-model"])

    # Log system message
    logger.add_system_message(config["benchmark-model"].system_prompt)

    # Send examples once at the beginning
    param_dim = params_class.param_dim()
    max_strokes = config.max_strokes

    examples_text = f"Here are example stroke parameters and their rendered outputs. Each stroke has {param_dim} parameters:\n\n{example_params_text}\n\nThe rendered outputs are shown in the grid below, corresponding to the examples in left-to-right, top-to-bottom reading order."

    examples_content = [
        {"type": "text", "text": examples_text},
        {"type": "image", "image": example_grid, "name": "examples"},
    ]
    logger.add_user_message_with_content(examples_content)

    # Initialize conversation with examples for the model
    conversation_history = [
        {"type": "text", "text": examples_text},
        {"type": "image", "image": example_grid},
    ]

    # Track stats across all images
    image_stats = []
    total_response_time = 0.0

    # Process each target image
    for img_idx, image_path in enumerate(image_paths):
        print(f"\n{'='*80}")
        print(f"Processing image {img_idx + 1}/{len(image_paths)}: {image_path}")
        print(f"{'='*80}\n")

        # Load and preprocess target image
        print(f"Loading target image from: {image_path}")
        target_image = Image.open(image_path)

        # Strip alpha channel if present (convert RGBA to RGB)
        if target_image.mode == "RGBA":
            print("Converting RGBA to RGB...")
            background = Image.new("RGB", target_image.size, (0, 0, 0))
            background.paste(target_image, mask=target_image.split()[3])
            target_image = background
        elif target_image.mode != "RGB":
            print(f"Converting {target_image.mode} to RGB...")
            target_image = target_image.convert("RGB")

        # Crop to square and resize
        print("Cropping target image to square...")
        target_image = crop_to_square(target_image)
        target_image = target_image.resize(
            (canvas_size, canvas_size), Image.Resampling.LANCZOS
        )

        # Compute baseline MSE
        print("Computing baseline MSE (target vs blank canvas)...")
        blank_canvas = Image.new("RGB", (canvas_size, canvas_size), color="black")
        mse_baseline = compute_mse(target_image, blank_canvas)
        print(f"Baseline MSE: {mse_baseline:.6f}")

        # Build user message for this target
        target_text = f"Now, replicate this target image using the stroke tool. You may use up to {max_strokes} strokes. You may explain your reasoning for the stroke parameters you use, but make sure the stroke parameters are at the end of your response in a new line."

        target_user_content = [
            {"type": "text", "text": target_text},
            {"type": "image", "image": target_image, "name": f"target_{img_idx}"},
        ]
        logger.add_user_message_with_content(target_user_content)

        # Prepare content for model query (add to conversation history)
        query_content = conversation_history + [
            {"type": "text", "text": target_text},
            {"type": "image", "image": target_image},
        ]

        # Query the model and time it
        print("Querying model...")
        start_time = time.time()
        response = model.query(query_content)
        end_time = time.time()

        response_time = end_time - start_time
        total_response_time += response_time
        print(f"Response time: {response_time:.2f} seconds")

        # Log assistant response
        logger.add_assistant_message(response)

        # Add assistant response to conversation history
        conversation_history.append({"type": "text", "text": response})

        # Print the response
        print("\n" + "=" * 80)
        print("MODEL RESPONSE:")
        print("=" * 80)
        print(response)
        print("=" * 80 + "\n")

        # Parse the response
        print("Parsing stroke parameters...")
        parsed_params, parse_error = parse_stroke_params(
            response, params_class.param_dim()
        )

        # Initialize stats for this image
        img_stats = {
            "image_path": image_path,
            "image_index": img_idx,
            "response_time_seconds": response_time,
            "mse_baseline": float(mse_baseline),
        }

        if parsed_params is not None:
            print(f"Successfully parsed {parsed_params.shape[0]} strokes")
            img_stats["num_strokes_generated"] = int(parsed_params.shape[0])
            img_stats["parse_success"] = True

            # Save parsed parameters
            params_path = logger.output_dir / f"parsed_params_{img_idx}.txt"
            with open(params_path, "w") as f:
                f.write(response)

            # Render LLM's output
            print("Rendering LLM output...")
            try:
                llm_output = render_parsed_strokes(
                    parsed_params, params_class, canvas_size
                )
                logger.save_image(llm_output, f"llm_output_{img_idx}")
                print("LLM output rendered successfully")

                # Compute MSE
                print("Computing MSE...")
                mse = compute_mse(target_image, llm_output)
                img_stats["mse"] = float(mse)

                # Compute improvement
                improvement = mse_baseline - mse
                improvement_pct = (
                    (improvement / mse_baseline) * 100 if mse_baseline > 0 else 0
                )
                img_stats["mse_improvement"] = float(improvement)
                img_stats["mse_improvement_percent"] = float(improvement_pct)

                print(f"MSE: {mse:.6f}")
                print(f"Baseline MSE: {mse_baseline:.6f}")
                print(f"Improvement: {improvement:.6f} ({improvement_pct:.2f}%)")

            except Exception as e:
                print(f"Error rendering LLM output: {e}")
                img_stats["render_error"] = str(e)
        else:
            print(f"Failed to parse response: {parse_error}")
            img_stats["num_strokes_generated"] = 0
            img_stats["parse_success"] = False
            img_stats["parse_error"] = parse_error

        image_stats.append(img_stats)

    # Log aggregate stats
    logger.add_stat("num_images", len(image_paths))
    logger.add_stat("total_response_time_seconds", float(total_response_time))
    logger.add_stat("per_image_stats", image_stats)

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total images processed: {len(image_paths)}")
    print(f"Total response time: {total_response_time:.2f} seconds")
    successful_parses = sum(1 for s in image_stats if s.get("parse_success", False))
    print(f"Successfully parsed: {successful_parses}/{len(image_paths)}")
    if successful_parses > 0:
        avg_mse = (
            sum(s.get("mse", 0) for s in image_stats if "mse" in s) / successful_parses
        )
        print(f"Average MSE: {avg_mse:.6f}")
    print(f"{'='*80}\n")

    # Finalize logging
    logger.finalize()

if __name__ == "__main__":
    main()
