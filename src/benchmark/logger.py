"""Logging utilities for benchmark runs."""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from PIL import Image


class BenchmarkLogger:
    """Logger for saving benchmark run data."""

    def __init__(self, config: DictConfig, title: str = ""):
        """
        Initialize the benchmark logger.
        
        Args:
            config: The full benchmark configuration
            title: Optional title for the run (default: empty string)
        """
        self.config = config
        self.title = title if title else "untitled"

        # Create timestamp in format: 2025-10-10--00-14-24
        timestamp = datetime.now().strftime("%Y-%m-%d--%H-%M-%S")

        # Create output directory: output/benchmark/{timestamp}_{title}
        run_name = f"{timestamp}_{self.title}"
        self.output_dir = Path("output/benchmark") / run_name
        self.images_dir = self.output_dir / "images"

        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)

        # Initialize conversation log
        self.conversation = []

        # Initialize stats
        self.stats = {}

        print(f"Logging to: {self.output_dir}")

    def save_config(self):
        """Save the configuration to config.yaml"""
        config_path = self.output_dir / "config.yaml"
        with open(config_path, "w") as f:
            # Convert OmegaConf to YAML
            OmegaConf.save(self.config, f)

    def add_system_message(self, content: str):
        """Add system message to conversation log."""
        self.conversation.append({
            "role": "system",
            "content": content
        })

    def save_image(self, image: Image.Image, name: str) -> str:
        """
        Save an image to the images directory.

        Args:
            image: PIL Image to save
            name: Name for the image file (without extension)

        Returns:
            Relative path to the saved image
        """
        image_filename = f"{name}.png"
        image_path = self.images_dir / image_filename
        image.save(image_path)
        return f"images/{image_filename}"

    def add_user_message_with_image(self, image: Image.Image, image_index: int = 0) -> str:
        """
        Add user message with image to conversation log.
        
        Args:
            image: PIL Image to save
            image_index: Index for the image filename
            
        Returns:
            Relative path to the saved image
        """
        # Save image
        relative_path = self.save_image(image, f"image{image_index}")

        # Add to conversation
        self.conversation.append({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "path": relative_path
                }
            ]
        })

        return relative_path

    def add_user_message_with_content(self, content_items: list[dict]):
        """
        Add user message with mixed content (text and images).

        Args:
            content_items: List of content items, each being either:
                - {"type": "text", "text": "some text"}
                - {"type": "image", "image": PIL.Image, "name": "filename"}
        """
        formatted_content = []

        for item in content_items:
            if item["type"] == "text":
                formatted_content.append({"type": "text", "text": item["text"]})
            elif item["type"] == "image":
                # Save image and add reference
                relative_path = self.save_image(item["image"], item["name"])
                formatted_content.append({"type": "image", "path": relative_path})

        self.conversation.append({"role": "user", "content": formatted_content})

    def add_assistant_message(self, content: str):
        """Add assistant/model response to conversation log."""
        self.conversation.append({
            "role": "assistant",
            "content": content
        })

    def save_conversation(self):
        """Save the conversation log to conversation.json"""
        conversation_path = self.output_dir / "conversation.json"

        # Create the log structure
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "title": self.title,
            "provider": self.config["benchmark-model"].name,
            "model": self.config["benchmark-model"].model,
            "conversation": self.conversation
        }

        with open(conversation_path, "w") as f:
            json.dump(log_data, f, indent=2)

    def add_stat(self, key: str, value: Any):
        """Add a statistic to track."""
        self.stats[key] = value

    def save_stats(self):
        """Save statistics to stats.json"""
        stats_path = self.output_dir / "stats.json"

        with open(stats_path, "w") as f:
            json.dump(self.stats, f, indent=2)

    def finalize(self):
        """Finalize logging by saving config, conversation, and stats."""
        self.save_config()
        self.save_conversation()
        self.save_stats()
        print(f"Run saved to: {self.output_dir}")
