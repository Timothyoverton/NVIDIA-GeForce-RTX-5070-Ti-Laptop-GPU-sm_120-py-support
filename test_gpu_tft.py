import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU device:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class SimpleTimeSeriesDataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=30, num_features=10):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_features = num_features
        
        # Generate synthetic time series data
        np.random.seed(42)
        self.data = np.random.randn(num_samples, seq_len, num_features).astype(np.float32)
        self.targets = np.random.randn(num_samples, 1).astype(np.float32)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.targets[idx])

class SimpleTFT(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, num_heads=4, dropout=0.1):
        super(SimpleTFT, self).__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Multi-head attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Input projection
        x = self.input_projection(x)
        
        # Multi-head attention with residual connection
        attn_output, _ = self.attention(x, x, x)
        x = self.layer_norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.layer_norm2(x + self.dropout(ff_output))
        
        # Global average pooling and output projection
        x = x.mean(dim=1)  # Average over sequence length
        output = self.output_projection(x)
        
        return output

def train_model():
    # Hyperparameters
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 50
    seq_len = 30
    num_features = 10
    
    # Create dataset and dataloader
    dataset = SimpleTimeSeriesDataset(num_samples=1000, seq_len=seq_len, num_features=num_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Create model
    model = SimpleTFT(input_size=num_features).to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\nStarting training...")
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        
        model.train()
        for batch_idx, (data, targets) in enumerate(dataloader):
            data, targets = data.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"Epoch [{epoch+1}/{num_epochs}] completed. Average Loss: {avg_loss:.4f}")
        
        if torch.cuda.is_available():
            print(f"GPU Memory: {torch.cuda.memory_allocated(device) / 1024**2:.1f} MB / {torch.cuda.memory_reserved(device) / 1024**2:.1f} MB")
    
    print("\nTraining completed!")
    
    # Test inference
    model.eval()
    with torch.no_grad():
        test_input = torch.randn(1, seq_len, num_features).to(device)
        test_output = model(test_input)
        print(f"Test inference output: {test_output.item():.4f}")

if __name__ == "__main__":
    try:
        train_model()
        print("\nGPU test completed successfully!")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()