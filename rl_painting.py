"""RL Painting — environment validation script (random policy).

Runs a random policy through the PaintEnv to validate the full environment
loop before actor/critic are implemented.

Usage:
    python rl_painting.py stroke_renderer_run=output/stroke_rendering/<run_dir>
"""

import logging

import hydra
import torch
import torchvision.utils as vutils
from omegaconf import DictConfig, OmegaConf
from pathlib import Path

import wandb
from src.strokes.circle import Circle
from src.training.rl_painting import ClassicalRenderer, NeuralRenderer, PaintEnv, PaintEnvConfig
from src.training.rl_painting.dataset import load_mnist
from src.training.stroke_rendering.setup import load_checkpoint
from src.training.utils import setup_logging, setup_output_dir


@hydra.main(version_base=None, config_path="config", config_name="rl_painting")
def main(config: DictConfig) -> None:
    output_dir = setup_output_dir("rl_painting", config.get("name", ""))
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)
    logger.info(f"Output directory: {output_dir}")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ------------------------------------------------------------------
    # Load pretrained stroke renderer
    # ------------------------------------------------------------------
    if not config.stroke_renderer_run:
        raise ValueError("stroke_renderer_run must be set to a pretrained run directory")

    renderer_run = Path(config.stroke_renderer_run)
    logger.info(f"Loading stroke renderer from {renderer_run}")
    _, stroke, renderer_model, _ = load_checkpoint(renderer_run, device=device)
    renderer_model.eval()
    param_dim = stroke.param_dim()
    logger.info(f"Stroke: {stroke.config.name}, param_dim={param_dim}")

    neural_renderer = NeuralRenderer(renderer_model)

    # ------------------------------------------------------------------
    # Load MNIST
    # ------------------------------------------------------------------
    canvas_size = config.dataset.canvas_size
    logger.info(f"Loading MNIST (canvas_size={canvas_size})...")
    target_images = load_mnist(
        split="train",
        canvas_size=canvas_size,
        data_dir=config.dataset.data_dir,
    ).to(device)
    logger.info(f"MNIST loaded: {target_images.shape}")

    # ------------------------------------------------------------------
    # Save config
    # ------------------------------------------------------------------
    OmegaConf.save(config, output_dir / "config.yaml")

    # ------------------------------------------------------------------
    # WandB
    # ------------------------------------------------------------------
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled:
        wandb.init(mode="disabled")
    else:
        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=config.wandb.name or config.get("name") or None,
            tags=list(config.wandb.tags),
            config=OmegaConf.to_container(config, resolve=True),
        )

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    env_config = PaintEnvConfig(
        batch_size=config.env.batch_size,
        max_steps=config.env.max_steps,
        strokes_per_step=config.env.strokes_per_step,
        param_dim=param_dim,
        canvas_size=canvas_size,
    )
    env = PaintEnv(
        config=env_config,
        renderer=neural_renderer,
        target_images=target_images,
        device=device,
    )

    action_dim = config.env.strokes_per_step * param_dim

    # ------------------------------------------------------------------
    # Random policy loop
    # ------------------------------------------------------------------
    logger.info(f"Running {config.num_episodes} episodes with random policy...")

    for episode in range(config.num_episodes):
        obs = env.reset()
        episode_reward = torch.zeros(config.env.batch_size, device=device)

        for _ in range(config.env.max_steps):
            action = torch.rand(config.env.batch_size, action_dim, device=device)
            obs, reward, done = env.step(action)
            episode_reward += reward
            if done:
                break

        mean_reward = episode_reward.mean().item()

        if episode % config.wandb.log_interval == 0:
            logger.info(f"Episode {episode+1}/{config.num_episodes} — mean_reward={mean_reward:.4f}")
            wandb.log({"episode_reward": mean_reward}, step=episode)

        if episode % config.wandb.vis_interval == 0:
            # Log a grid of final canvas vs target for the first 8 examples
            n_vis = min(8, config.env.batch_size)
            canvas_grid = vutils.make_grid(env.canvas[:n_vis].clamp(0, 1), nrow=n_vis)
            target_grid = vutils.make_grid(env.target[:n_vis].clamp(0, 1), nrow=n_vis)
            wandb.log({
                "canvas": wandb.Image(canvas_grid.permute(1, 2, 0).cpu().numpy()),
                "target": wandb.Image(target_grid.permute(1, 2, 0).cpu().numpy()),
            }, step=episode)

    # ------------------------------------------------------------------
    # Save final canvas sample
    # ------------------------------------------------------------------
    n_save = min(16, config.env.batch_size)
    grid = vutils.make_grid(env.canvas[:n_save].clamp(0, 1), nrow=4)
    vutils.save_image(grid, output_dir / "final_canvas.png")
    logger.info(f"Final canvas saved to {output_dir / 'final_canvas.png'}")

    wandb.finish()
    logger.info(f"Done. All outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
