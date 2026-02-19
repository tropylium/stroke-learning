"""
Quick sanity check for NaiveTransformer implementation.
"""
import torch
from naive_transformer import NaiveTransformer, NaiveTransformerConfig


def test_model_instantiation():
    """Test that the model can be instantiated."""
    config = NaiveTransformerConfig(
        image_size=64,
        image_channels=4,
        embedding_dim=256,
        stroke_param_dim=10,
        num_examples=4,  # 4 example pairs (query not included)
        num_conv_layers=4,
        num_attention_heads=8,
        num_transformer_layers=4,
        feedforward_dim=1024,
        dropout=0.1
    )
    
    model = NaiveTransformer(config)
    print("✓ Model instantiated successfully")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


def test_forward_pass():
    """Test that a forward pass works."""
    config = NaiveTransformerConfig(
        image_size=64,
        image_channels=4,
        embedding_dim=256,
        stroke_param_dim=10,
        num_examples=4,  # 4 example pairs (query not included)
        num_conv_layers=4,
        num_attention_heads=8,
        num_transformer_layers=4,
        feedforward_dim=1024,
        dropout=0.1
    )
    
    model = NaiveTransformer(config)
    model.eval()
    
    # Create dummy data
    batch_size = 2
    images = torch.randn(batch_size, 5, 4, 64, 64)  # 5 images (4 examples + 1 query)
    strokes = torch.randn(batch_size, 4, 10)  # 4 example strokes
    
    # Forward pass
    with torch.no_grad():
        output = model(images, strokes)
    
    print("✓ Forward pass successful")
    print(f"  Input images shape: {images.shape}")
    print(f"  Input strokes shape: {strokes.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected output shape: ({batch_size}, {config.stroke_param_dim})")
    
    assert output.shape == (batch_size, config.stroke_param_dim), \
        f"Output shape mismatch: {output.shape} != ({batch_size}, {config.stroke_param_dim})"
    print("✓ Output shape is correct")


def test_gradient_flow():
    """Test that gradients can flow through the model."""
    config = NaiveTransformerConfig(
        image_size=64,
        image_channels=4,
        embedding_dim=256,
        stroke_param_dim=10,
        num_examples=4,
        num_conv_layers=4,
        num_attention_heads=8,
        num_transformer_layers=4,
        feedforward_dim=1024,
        dropout=0.1
    )
    
    model = NaiveTransformer(config)
    model.train()
    
    # Create dummy data
    batch_size = 2
    images = torch.randn(batch_size, 5, 4, 64, 64)
    strokes = torch.randn(batch_size, 4, 10)
    target = torch.randn(batch_size, 10)
    
    # Forward pass
    output = model(images, strokes)
    
    # Compute loss and backward
    loss = torch.nn.functional.mse_loss(output, target)
    loss.backward()
    
    print("✓ Backward pass successful")
    
    # Check that gradients exist
    has_grad = sum(1 for p in model.parameters() if p.grad is not None)
    total_params = sum(1 for p in model.parameters())
    print(f"  Parameters with gradients: {has_grad}/{total_params}")
    
    assert has_grad == total_params, "Not all parameters have gradients"
    print("✓ All parameters have gradients")


if __name__ == "__main__":
    print("Testing NaiveTransformer implementation...\n")
    
    print("Test 1: Model instantiation")
    test_model_instantiation()
    print()
    
    print("Test 2: Forward pass")
    test_forward_pass()
    print()
    
    print("Test 3: Gradient flow")
    test_gradient_flow()
    print()
    
    print("All tests passed! ✓")
