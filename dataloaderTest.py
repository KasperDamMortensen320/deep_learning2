import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from TestDataLoader import TestDataLoader # Import your custom class

# --- 1. Define the Corrected Transform Pipeline ---
# This matches the pipeline used for validation/testing in your train.py, 
# but with the crucial fix: ToTensor() is moved to the START for NumPy input.

val_test_transform = transforms.Compose([
    # 1. Convert NumPy array (H, W, C) to Tensor (C, H, W) and scale to 0-1
    transforms.ToTensor(),
    
    # 2. Perform Resizing/Cropping (These are now operating on a Tensor)
    transforms.Resize((224, 224), antialias=True),
    transforms.CenterCrop(224),
    
    # 3. Perform Normalization (Must be a Tensor)
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# --- 2. Define Data Root and Parameters ---

# ASSUMPTION: The 'data' folder and 'test' subfolder exist relative to this script.
test_root = os.path.join("data", "test") 
BATCH_SIZE = 8

# Check if the directory exists
if not os.path.isdir(test_root):
    print(f"Error: Data directory not found at {test_root}")
    print("Please ensure your data structure is: data/test/NORMAL/ and data/test/PNEUMONIA/")
    exit()

# --- 3. Instantiate Dataset and DataLoader ---

print(f"Attempting to load data from: {test_root}")
try:
    # This calls TestDataLoader.__init__
    test_dataset = TestDataLoader(data_dir=test_root, transform=val_test_transform)
    
    # Check if any files were found
    if len(test_dataset) == 0:
        print("Warning: Test dataset size is 0. Check file paths and .txt existence.")
        exit()

    print(f"Test size: {len(test_dataset)} samples found.")
    
    # Instantiate the DataLoader (num_workers=0 to prevent hanging)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=0
    )

    # --- 4. Run the Pipeline Test ---
    
    print(f"Attempting to fetch {BATCH_SIZE} samples (one batch)...")
    
    # Use the DataLoader iterator to force data loading and transformation
    for i, (images, labels) in enumerate(test_loader):
        print("\n--- SUCCESSFULLY LOADED BATCH ---")
        print(f"Batch {i+1} loaded.")
        print(f"Images Tensor Shape: {images.shape}")
        print(f"Labels Tensor Shape: {labels.shape}")
        
        # Check for expected dimensions (Batch, Channels, Height, Width)
        expected_shape = (BATCH_SIZE, 3, 224, 224)
        if images.shape == expected_shape:
            print("SUCCESS: Tensor shape is correct (Batch, 3, 224, 224).")
        else:
            print(f"WARNING: Unexpected tensor shape: {images.shape}. Expected: {expected_shape}.")

        # Only test the first batch
        break
        
    print("\nData loading test finished successfully.")

except Exception as e:
    print("\n--- DATA LOADING FAILED ---")
    print(f"An error occurred during data processing: {e}")
    # Print the full traceback for immediate debugging
    import traceback
    traceback.print_exc()