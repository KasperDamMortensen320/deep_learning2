import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import warnings

# Suppress common user warnings
warnings.filterwarnings("ignore")

# --- 1. Custom Conv2D Implementation (Your Code) ---

class our_conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size
        
        self.stride = stride
        self.padding = padding

        # Learnable weights and bias
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1])
        )
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # x: (batch_size, in_channels, H_in, W_in)
        B, C_in, H_in, W_in = x.shape
        
        # Calculate the expected output dimensions
        H_out = (H_in + 2 * self.padding - self.kernel_size[0]) // self.stride + 1
        W_out = (W_in + 2 * self.padding - self.kernel_size[1]) // self.stride + 1
        
        # --- Step 1: Use nn.Unfold (im2col) to extract all sliding patches ---
        unfold = nn.Unfold(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding
        )
        # patches_col: (B, C_in * Kh * Kw, H_out * W_out)
        patches_col = unfold(x)
        
        # --- Step 2: Reshape the Weight matrix for MatMul ---
        weight_flat = self.weight.view(self.out_channels, -1)
        
        # --- Step 3: Perform Batch Matrix Multiplication (BMM) ---
        # output_flat: (B, C_out, H_out * W_out)
        # Use expand to broadcast the weight matrix across the batch dimension B
        output_flat = torch.bmm(weight_flat.unsqueeze(0).expand(B, -1, -1), patches_col)
        
        # --- Step 4: Add Bias and Reshape to Final Output Shape ---
        output_flat = output_flat + self.bias.view(1, -1, 1)

        # Reshape to final convolution output: (B, C_out, H_out, W_out)
        output = output_flat.view(B, self.out_channels, H_out, W_out)

        return output

# --- 2. Network Definition ---

class Network(nn.Module):
    def __init__(self, num_classes=2):
        super(Network, self).__init__()
        # Initial image size assumption: 128x128
        self.features = nn.Sequential(
            our_conv2d(3, 32, 3, padding=1),  # Size: 128x128
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),               # Size: 64x64
            our_conv2d(32, 64, 3, padding=1), # Size: 64x64
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),               # Size: 32x32
            our_conv2d(64, 128, 3, padding=1),# Size: 32x32
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),               # Size: 16x16
            our_conv2d(128, 256, 3, padding=1),# Size: 16x16
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),               # Size: 8x8
        )
        
        # Final feature map size: 256 channels * 8 * 8 spatial
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# ----------------------------------------------------------------------
# --- 3. Synthetic Data Generator (Replaces ImageFolder) ---
# ----------------------------------------------------------------------

class SyntheticDataset(Dataset):
    """Generates random noise images to test model mechanics."""
    def __init__(self, num_samples, image_size=128, num_classes=2):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        
        print(f"Generating {num_samples} synthetic images (Noise)...")
        # Create random tensors: (N, Channels, H, W)
        self.data = torch.randn(num_samples, 3, image_size, image_size)
        # Create random labels: (N,)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Return tensor and label directly
        return self.data[idx], self.labels[idx]

# --- Configuration ---
BATCH_SIZE = 16 # Small batch size for testing
IMAGE_SIZE = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Create Synthetic DataLoaders ---
# We create 100 fake images for training, 20 for validation
train_dataset = SyntheticDataset(num_samples=100, image_size=IMAGE_SIZE)
validation_dataset = SyntheticDataset(num_samples=20, image_size=IMAGE_SIZE)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ----------------------------------------------------------------------
# --- 4. PRE-FLIGHT CHECK: Verify our_conv2d vs Built-in ---
# ----------------------------------------------------------------------
print("\n--- 4.1 Testing Custom Layer Mechanics ---")
test_input = torch.randn(2, 3, 32, 32).to(device)
custom_layer = our_conv2d(3, 16, kernel_size=3, padding=1).to(device)
official_layer = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)

try:
    out_custom = custom_layer(test_input)
    out_official = official_layer(test_input)
    print(f"Input Shape: {test_input.shape}")
    print(f"Custom Layer Output Shape:   {out_custom.shape}")
    print(f"Official Layer Output Shape: {out_official.shape}")
    
    if out_custom.shape == out_official.shape:
        print("✅ SUCCESS: Output shapes match!")
    else:
        print("❌ ERROR: Shapes do not match.")
except Exception as e:
    print(f"❌ CRITICAL ERROR in custom layer: {e}")
    exit()

# ----------------------------------------------------------------------
# --- 5. Model Training Loop (Test Run) ---
# ----------------------------------------------------------------------

model = Network(num_classes=2).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

NUM_EPOCHS = 10 # Kept short for testing
print(f"\n--- 5.1 Starting Training Loop ({NUM_EPOCHS} Epochs) ---")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    
    for i, data in enumerate(train_loader):
        inputs, labels = data[0].to(device), data[1].to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    # --- Validation phase ---
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in validation_loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = running_loss / len(train_loader)
    acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {acc:.2f}%")

print("\nTraining finished successfully. Your custom Conv2d works within the network!")