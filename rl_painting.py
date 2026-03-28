"""RL Painting — DDPG training entry point.

Usage:
    python rl_painting.py stroke_renderer_run=output/stroke_rendering/<run_dir>
"""

import logging
from pathlib import Path

import hydra
import torch
import torchvision.utils as vutils
from omegaconf import DictConfig, OmegaConf

import wandb
from src.training.rl_painting import (
    DDPG,
    DDPGConfig,
    DiscriminatorConfig,
    GANReward,
    NeuralRenderer,
    PaintEnv,
    PaintEnvConfig,
)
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
    # Load pretrained stroke renderer (frozen)
    # ------------------------------------------------------------------
    if not config.stroke_renderer_run:
        raise ValueError("stroke_renderer_run must be set to a pretrained run directory")

    renderer_run = Path(config.stroke_renderer_run)
    logger.info(f"Loading stroke renderer from {renderer_run}")
    _, stroke, renderer_model, _ = load_checkpoint(renderer_run, device=device)
    renderer_model.eval()
    for p in renderer_model.parameters():
        p.requires_grad_(False)
    param_dim = stroke.param_dim()
    logger.info(f"Stroke: {stroke.config.name}, param_dim={param_dim}")

    neural_renderer = NeuralRenderer(renderer_model)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    canvas_size = config.dataset.canvas_size
    logger.info(f"Loading MNIST train split (canvas_size={canvas_size})...")
    target_images = load_mnist(
        split="train",
        canvas_size=canvas_size,
        data_dir=config.dataset.data_dir,
    ).to(device)
    logger.info(f"MNIST loaded: {target_images.shape}")

    # ------------------------------------------------------------------
    # Config objects
    # ------------------------------------------------------------------
    env_config = PaintEnvConfig(
        batch_size=config.env.batch_size,
        max_steps=config.env.max_steps,
        strokes_per_step=config.env.strokes_per_step,
        param_dim=param_dim,
        canvas_size=canvas_size,
    )
    ddpg_config = DDPGConfig(
        actor_depth=config.ddpg.actor_depth,
        critic_depth=config.ddpg.critic_depth,
        tau=config.ddpg.tau,
        discount=config.ddpg.discount,
        batch_size=config.ddpg.batch_size,
        buffer_capacity=config.ddpg.buffer_capacity,
        actor_lr=config.ddpg.actor_lr,
        critic_lr=config.ddpg.critic_lr,
        noise_std=config.ddpg.noise_std,
    )

    # ------------------------------------------------------------------
    # Environment and agent
    # ------------------------------------------------------------------
    env = PaintEnv(
        config=env_config,
        renderer=neural_renderer,
        target_images=target_images,
        device=device,
    )

    gan_reward = None
    if config.discriminator.enabled:
        disc_config = DiscriminatorConfig(
            gradient_penalty_lambda=config.discriminator.gradient_penalty_lambda,
            lr=config.discriminator.lr,
            tau=config.discriminator.tau,
        )
        gan_reward = GANReward(disc_config, device)
        logger.info("WGAN discriminator reward enabled")

    agent = DDPG(
        config=ddpg_config,
        env_config=env_config,
        renderer=neural_renderer,
        device=device,
        gan_reward=gan_reward,
    )

    action_dim = env_config.strokes_per_step * param_dim
    logger.info(
        f"Action dim: {action_dim}, Buffer capacity: {ddpg_config.buffer_capacity}"
    )

    # ------------------------------------------------------------------
    # Save config
    # ------------------------------------------------------------------
    OmegaConf.save(config, output_dir / "config.yaml")

    # ------------------------------------------------------------------
    # WandB
    # ------------------------------------------------------------------
    if config.wandb.get("disabled", False):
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
    # Training loop
    # ------------------------------------------------------------------
    num_episodes = config.training.num_episodes
    warmup_episodes = config.training.warmup_episodes
    updates_per_ep = config.training.updates_per_episode
    checkpoint_every = config.training.checkpoint_interval

    logger.info(
        f"Training for {num_episodes} episodes "
        f"({warmup_episodes} warmup, {updates_per_ep} updates/ep)"
    )

    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = torch.zeros(env_config.batch_size, device=device)
        warming_up = episode < warmup_episodes

        for _ in range(env_config.max_steps):
            if warming_up:
                action = torch.rand(env_config.batch_size, action_dim, device=device)
            else:
                action = agent.select_action(obs, noise=True)

            next_obs, reward, done = env.step(action)
            agent.push(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_reward += reward

        # Policy updates
        update_metrics: dict = {}
        if not warming_up:
            for _ in range(updates_per_ep):
                result = agent.update()
                if result is not None:
                    update_metrics = result  # keep last update's metrics

        # Logging
        if episode % config.wandb.log_interval == 0:
            mean_reward = episode_reward.mean().item()
            mse = env.last_dist.mean().item()
            log_dict = {
                "episode_reward": mean_reward,
                "mse": mse,
                "episode": episode,
                **update_metrics,
            }
            wandb.log(log_dict, step=episode)
            status = "warmup" if warming_up else "training"
            extra = "  ".join(f"{k}={v:.4f}" for k, v in update_metrics.items())
            logger.info(
                f"[{status}] Episode {episode+1}/{num_episodes} — "
                f"reward={mean_reward:.4f}" + (f"  {extra}" if extra else "")
            )

        # Visualisation
        if episode % config.wandb.vis_interval == 0:
            n_vis = min(4, env_config.batch_size)
            canvas_grid = vutils.make_grid(env.canvas[:n_vis].clamp(0, 1), nrow=n_vis)
            target_grid = vutils.make_grid(env.target[:n_vis].clamp(0, 1), nrow=n_vis)
            wandb.log(
                {
                    "canvas": wandb.Image(canvas_grid.permute(1, 2, 0).cpu().numpy()),
                    "target": wandb.Image(target_grid.permute(1, 2, 0).cpu().numpy()),
                },
                step=episode,
            )

        # Checkpoint
        if (episode + 1) % checkpoint_every == 0:
            ckpt_dir = output_dir / f"checkpoint_{episode+1:05d}"
            agent.save(ckpt_dir)
            logger.info(f"Checkpoint saved to {ckpt_dir}")

    # ------------------------------------------------------------------
    # Final save
    # ------------------------------------------------------------------
    agent.save(output_dir / "final_model")
    n_save = min(16, env_config.batch_size)
    vutils.save_image(
        vutils.make_grid(env.canvas[:n_save].clamp(0, 1), nrow=4),
        output_dir / "final_canvas.png",
    )
    logger.info(f"Done. All outputs saved to {output_dir}")
    wandb.finish()


if __name__ == "__main__":
    main()
