import jax
import jax.numpy as jnp
from jax import random, grad, jit, vmap
import numpy as np
from typing import NamedTuple

print("JAX version:", jax.__version__)
print("Available devices:", jax.devices())
print("Default device:", jax.devices()[0])

if len(jax.devices()) > 1 or 'gpu' in str(jax.devices()[0]).lower():
    print("GPU devices found!")
else:
    print("Only CPU device available")

class TFTParams(NamedTuple):
    input_proj_w: jnp.ndarray
    input_proj_b: jnp.ndarray
    attn_q_w: jnp.ndarray
    attn_k_w: jnp.ndarray
    attn_v_w: jnp.ndarray
    attn_out_w: jnp.ndarray
    attn_out_b: jnp.ndarray
    ff_w1: jnp.ndarray
    ff_b1: jnp.ndarray
    ff_w2: jnp.ndarray
    ff_b2: jnp.ndarray
    layer_norm1_scale: jnp.ndarray
    layer_norm1_bias: jnp.ndarray
    layer_norm2_scale: jnp.ndarray
    layer_norm2_bias: jnp.ndarray
    output_w1: jnp.ndarray
    output_b1: jnp.ndarray
    output_w2: jnp.ndarray
    output_b2: jnp.ndarray

def init_tft_params(key, input_size, hidden_size=64, num_heads=4):
    keys = random.split(key, 19)
    
    def xavier_init(key, shape):
        return random.normal(key, shape) * jnp.sqrt(2.0 / sum(shape))
    
    return TFTParams(
        input_proj_w=xavier_init(keys[0], (input_size, hidden_size)),
        input_proj_b=jnp.zeros((hidden_size,)),
        
        attn_q_w=xavier_init(keys[1], (hidden_size, hidden_size)),
        attn_k_w=xavier_init(keys[2], (hidden_size, hidden_size)),
        attn_v_w=xavier_init(keys[3], (hidden_size, hidden_size)),
        attn_out_w=xavier_init(keys[4], (hidden_size, hidden_size)),
        attn_out_b=jnp.zeros((hidden_size,)),
        
        ff_w1=xavier_init(keys[5], (hidden_size, hidden_size * 2)),
        ff_b1=jnp.zeros((hidden_size * 2,)),
        ff_w2=xavier_init(keys[6], (hidden_size * 2, hidden_size)),
        ff_b2=jnp.zeros((hidden_size,)),
        
        layer_norm1_scale=jnp.ones((hidden_size,)),
        layer_norm1_bias=jnp.zeros((hidden_size,)),
        layer_norm2_scale=jnp.ones((hidden_size,)),
        layer_norm2_bias=jnp.zeros((hidden_size,)),
        
        output_w1=xavier_init(keys[7], (hidden_size, hidden_size // 2)),
        output_b1=jnp.zeros((hidden_size // 2,)),
        output_w2=xavier_init(keys[8], (hidden_size // 2, 1)),
        output_b2=jnp.zeros((1,))
    )

def layer_norm(x, scale, bias, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return scale * (x - mean) / jnp.sqrt(var + eps) + bias

def multi_head_attention(x, params, num_heads=4, dropout=0.1):
    seq_len, hidden_size = x.shape
    head_dim = hidden_size // num_heads
    
    q = jnp.dot(x, params.attn_q_w).reshape(seq_len, num_heads, head_dim)
    k = jnp.dot(x, params.attn_k_w).reshape(seq_len, num_heads, head_dim)
    v = jnp.dot(x, params.attn_v_w).reshape(seq_len, num_heads, head_dim)
    
    # Scaled dot-product attention
    scores = jnp.einsum('shd,Shd->hsS', q, k) / jnp.sqrt(head_dim)
    attn_weights = jax.nn.softmax(scores, axis=-1)
    attn_output = jnp.einsum('hsS,Shd->shd', attn_weights, v)
    
    # Reshape and project
    attn_output = attn_output.reshape(seq_len, hidden_size)
    return jnp.dot(attn_output, params.attn_out_w) + params.attn_out_b

def tft_forward(params, x):
    # Input projection
    x = jnp.dot(x, params.input_proj_w) + params.input_proj_b
    
    # Multi-head attention with residual connection
    attn_output = multi_head_attention(x, params)
    x = layer_norm(x + attn_output, params.layer_norm1_scale, params.layer_norm1_bias)
    
    # Feed-forward with residual connection
    ff_output = jnp.dot(x, params.ff_w1) + params.ff_b1
    ff_output = jax.nn.relu(ff_output)
    ff_output = jnp.dot(ff_output, params.ff_w2) + params.ff_b2
    
    x = layer_norm(x + ff_output, params.layer_norm2_scale, params.layer_norm2_bias)
    
    # Global average pooling and output projection
    x = jnp.mean(x, axis=0)  # Average over sequence length
    x = jnp.dot(x, params.output_w1) + params.output_b1
    x = jax.nn.relu(x)
    output = jnp.dot(x, params.output_w2) + params.output_b2
    
    return output

def mse_loss(params, x_batch, y_batch):
    predictions = vmap(lambda x: tft_forward(params, x))(x_batch)
    return jnp.mean((predictions.squeeze() - y_batch.squeeze()) ** 2)

@jit
def update_params(params, grads, learning_rate=0.001):
    return jax.tree_util.tree_map(lambda p, g: p - learning_rate * g, params, grads)

def generate_synthetic_data(key, num_samples=1000, seq_len=30, num_features=10):
    key1, key2 = random.split(key)
    
    data = random.normal(key1, (num_samples, seq_len, num_features))
    targets = random.normal(key2, (num_samples, 1))
    
    return data, targets

def train_jax_tft():
    print("\n=== JAX TFT Training ===")
    
    # Hyperparameters
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 50
    seq_len = 30
    num_features = 10
    
    # Initialize
    key = random.PRNGKey(42)
    key, init_key, data_key = random.split(key, 3)
    
    # Create synthetic data
    data, targets = generate_synthetic_data(data_key, num_samples=1000, seq_len=seq_len, num_features=num_features)
    print(f"Data shape: {data.shape}, Targets shape: {targets.shape}")
    
    # Initialize model parameters
    params = init_tft_params(init_key, input_size=num_features)
    
    # Count parameters
    param_count = sum(jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x: x.size, params)))
    print(f"Model parameters: {param_count:,}")
    
    # JIT compile the loss and gradient functions
    loss_fn = jit(mse_loss)
    grad_fn = jit(grad(mse_loss))
    
    print("\nStarting training...")
    
    num_batches = len(data) // batch_size
    
    for epoch in range(num_epochs):
        key, shuffle_key = random.split(key)
        
        # Shuffle data
        perm = random.permutation(shuffle_key, len(data))
        data_shuffled = data[perm]
        targets_shuffled = targets[perm]
        
        total_loss = 0.0
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            
            batch_data = data_shuffled[start_idx:end_idx]
            batch_targets = targets_shuffled[start_idx:end_idx]
            
            # Compute loss and gradients
            loss = loss_fn(params, batch_data, batch_targets)
            grads = grad_fn(params, batch_data, batch_targets)
            
            # Update parameters
            params = update_params(params, grads, learning_rate)
            
            total_loss += loss
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{num_batches}], Loss: {loss:.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"Epoch [{epoch+1}/{num_epochs}] completed. Average Loss: {avg_loss:.4f}")
        
        # Memory info (if available)
        try:
            device = jax.devices()[0]
            if hasattr(device, 'memory_stats'):
                mem_stats = device.memory_stats()
                print(f"Device memory: {mem_stats}")
        except:
            pass
    
    print("\nTraining completed!")
    
    # Test inference
    test_input = random.normal(key, (1, seq_len, num_features))
    test_output = tft_forward(params, test_input[0])
    print(f"Test inference output: {test_output.item():.4f}")

if __name__ == "__main__":
    try:
        train_jax_tft()
        print("\nJAX GPU test completed successfully!")
    except Exception as e:
        print(f"\nError during JAX training: {e}")
        import traceback
        traceback.print_exc()