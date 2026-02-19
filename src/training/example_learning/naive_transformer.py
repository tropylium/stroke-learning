import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel


class NaiveTransformerConfig(BaseModel):
    image_size: int # size of stroke output image
    image_channels: int # channels of stroke output image
    embedding_dim: int # unified embedding dimension for both images and strokes
    stroke_param_dim: int # dimension of stroke parameters
    num_examples: int # number of example (image, stroke) pairs (not including query)
    num_conv_layers: int # number of convolutional downsampling layers in image embedder
    num_attention_heads: int # number of attention heads in transformer
    num_transformer_layers: int # number of transformer encoder layers
    feedforward_dim: int # dimension of feedforward network in transformer
    dropout: float = 0.1 # dropout rate for transformer


class ConvDownBlock(nn.Module):
    """Convolutional block with strided downsampling and optional residual connection."""
    
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int):
        """
        A block with two conv layers and strided downsampling.

        Args:
            in_channels: Input channels
            mid_channels: Intermediate channels after first conv
            out_channels: Output channels after downsampling
        """
        super().__init__()
        
        # Main path
        # First conv: in -> mid (same spatial size)
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.norm1 = nn.InstanceNorm2d(mid_channels)
        
        # Second conv: mid -> out with stride=2 (halves spatial dimensions)
        self.conv2 = nn.Conv2d(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.norm2 = nn.InstanceNorm2d(out_channels)
        
        # Projection shortcut: match output dimensions
        # 1×1 conv with stride=2 to match spatial size and channels
        self.shortcut = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=2,
            padding=0
        )

    def forward(self, x):
        # Main path
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.silu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Residual connection (if enabled)
        identity = self.shortcut(x)
        out = out + identity
        
        out = F.silu(out)  # Activation after addition (or just after conv if no residual)
        
        return out


class StrokeEmbedder(nn.Module):
    """
    Simple linear projection for stroke parameters to embedding space.
    """
    def __init__(self, stroke_param_dim: int, embedding_dim: int):
        super().__init__()
        self.proj = nn.Linear(stroke_param_dim, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)
    
    def forward(self, x):
        return self.norm(self.proj(x))


class NaiveImageEmbedder(nn.Module):
    """
    Simple CNN model that produces compressed embedding vectors for images.
    Uses num_conv_layers convolutional downsampling blocks followed by a single linear projection.
    """
    def __init__(self, input_channels: int, image_size: int, embedding_dim: int, num_conv_layers: int):
        super().__init__()

        # Build conv blocks
        self.conv_blocks = nn.ModuleList()
        current_channels = input_channels
        
        for i in range(num_conv_layers):
            next_channels = current_channels * 2
            mid_channels = (current_channels + next_channels) // 2
            self.conv_blocks.append(ConvDownBlock(current_channels, mid_channels, next_channels))
            current_channels = next_channels
        
        # Calculate final spatial size after conv blocks
        final_spatial_size = image_size // (2 ** num_conv_layers)
        assert final_spatial_size >= 1, \
            f"Spatial dimensions went below 1: {image_size} // 2^{num_conv_layers} = {final_spatial_size}"
        
        # Calculate flattened dimension
        flattened_dim = current_channels * (final_spatial_size ** 2)
        
        # Single linear projection to embedding dimension
        self.projection = nn.Linear(flattened_dim, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, x):
        # Conv blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Flatten
        x = x.flatten(start_dim=1)
        
        # Project to embedding dimension
        x = self.projection(x)
        x = self.norm(x)
        
        return x


class NaiveTransformer(nn.Module):
    """
    Simple transformer model for learning from examples. 
    """
    def __init__(self, config: NaiveTransformerConfig):
        super().__init__()
        self.config = config
        
        # Image embedder: CNN-based compression
        self.image_embedder = NaiveImageEmbedder(
            input_channels=config.image_channels,
            image_size=config.image_size,
            embedding_dim=config.embedding_dim,
            num_conv_layers=config.num_conv_layers
        )
        
        # Stroke embedder: simple linear projection
        self.stroke_embedder = StrokeEmbedder(
            stroke_param_dim=config.stroke_param_dim,
            embedding_dim=config.embedding_dim
        )
        
        # Pair ID embeddings: one for each example pair + one for query image + one for query token
        # num_examples example pairs + 1 query image + 1 query token = num_examples + 2 embeddings
        self.pair_embeddings = nn.Embedding(
            num_embeddings=config.num_examples + 2,
            embedding_dim=config.embedding_dim
        )
        
        # Learnable query token
        self.query_token = nn.Parameter(torch.randn(1, 1, config.embedding_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_dim,
            nhead=config.num_attention_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation='gelu',
            batch_first=False,  # We'll transpose to (seq_len, batch, dim)
            norm_first=True  # Pre-norm architecture for better training
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_transformer_layers
        )
        
        # Prediction head: simple linear layer
        self.prediction_head = nn.Linear(config.embedding_dim, config.stroke_param_dim)
    
    def forward(self, images: torch.Tensor, strokes: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for few-shot stroke prediction.
        
        Args:
            images: (batch, num_examples + 1, channels, height, width)
                All images including the query image at the end
            strokes: (batch, num_examples, stroke_param_dim)
                Example stroke parameters (no stroke for query image)
        
        Returns:
            predicted_params: (batch, stroke_param_dim)
                Predicted stroke parameters for the query image
        """
        batch_size, num_images = images.shape[:2]
        num_example_strokes = strokes.shape[1]
        
        # 1. Embed all images
        # Reshape: (B, N, C, H, W) -> (B*N, C, H, W)
        images_flat = images.view(-1, *images.shape[2:])
        image_embeddings = self.image_embedder(images_flat)
        # Reshape back: (B*N, embedding_dim) -> (B, N, embedding_dim)
        image_embeddings = image_embeddings.view(batch_size, num_images, -1)
        
        # 2. Embed all example strokes
        # (B, N-1, stroke_param_dim) -> (B, N-1, embedding_dim)
        stroke_embeddings = self.stroke_embedder(strokes)
        
        # 3. Add pair ID embeddings
        # For pair i: both img_i and stroke_i get pair_embedding[i]
        # Query image gets pair_embedding[num_examples]
        # Query token gets pair_embedding[num_examples + 1]
        
        # Get pair embeddings for all positions
        pair_ids = torch.arange(
            self.config.num_examples + 2, 
            device=images.device
        ).unsqueeze(0).expand(batch_size, -1)  # (B, num_examples + 2)
        pair_embeds = self.pair_embeddings(pair_ids)  # (B, num_examples + 2, embedding_dim)
        
        # 4. Build sequence by interleaving images and strokes
        sequence_tokens = []
        
        # Add example pairs: [img0, stroke0, img1, stroke1, ...]
        for i in range(num_example_strokes):
            # Add image with pair embedding
            img_token = image_embeddings[:, i, :] + pair_embeds[:, i, :]
            sequence_tokens.append(img_token)
            
            # Add stroke with pair embedding
            stroke_token = stroke_embeddings[:, i, :] + pair_embeds[:, i, :]
            sequence_tokens.append(stroke_token)
        
        # Add query image with its pair embedding
        query_img_token = image_embeddings[:, -1, :] + pair_embeds[:, num_example_strokes, :]
        sequence_tokens.append(query_img_token)
        
        # Add query token with its pair embedding
        query_token = self.query_token.expand(batch_size, -1, -1).squeeze(1)  # (B, embedding_dim)
        query_token = query_token + pair_embeds[:, num_example_strokes + 1, :]
        sequence_tokens.append(query_token)
        
        # Stack into sequence: (B, seq_len, embedding_dim)
        sequence = torch.stack(sequence_tokens, dim=1)
        
        # 5. Pass through transformer
        # Transpose to (seq_len, batch, embedding_dim) for transformer
        sequence = sequence.transpose(0, 1)
        output = self.transformer_encoder(sequence)
        # Transpose back to (batch, seq_len, embedding_dim)
        output = output.transpose(0, 1)
        
        # 6. Extract query token representation and predict
        query_repr = output[:, -1, :]  # Last token
        predicted_params = self.prediction_head(query_repr)
        
        return predicted_params
