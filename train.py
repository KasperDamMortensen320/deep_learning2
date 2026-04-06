import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from TestDataLoader import TestDataLoader
from Network import Network 



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============================================================
# EarlyStopping utility
# ============================================================

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), 'checkpoint.pt')
        self.val_loss_min = val_loss



def get_dataloaders(batch_size=8, val_ratio=0.3):
    train_root = os.path.join("data", "training")
    test_root = os.path.join("data", "test")

    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # No augmentation for validation and test
    val_test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        #transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # ImageFolder will detect classes from subfolder names: NORMAL, PNEUMONIA
    full_train_aug = datasets.ImageFolder(root=train_root, transform=train_transform)
    full_train_eval = datasets.ImageFolder(root=train_root, transform=val_test_transform)


    #make our own here
    test_dataset = TestDataLoader(data_dir=test_root, transform=val_test_transform)

    # Train / val split
    num_total = len(full_train_aug)
    num_val = int(val_ratio * num_total)
    num_train = num_total - num_val

    train_subset_aug, val_subset_tmp = random_split(
        full_train_aug,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(42)
    )

    val_indices = val_subset_tmp.indices
    val_dataset = Subset(full_train_eval, val_indices)
    train_dataset = train_subset_aug

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)#jsut a test, switch to true
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader



def train_model(num_epochs=30, lr=1e-4, weight_decay=1e-4):
    train_loader, val_loader,test_loader = get_dataloaders()# ,test_loader = get_dataloaders()

    model = Network(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    early_stopping = EarlyStopping(patience=7, verbose=False)

    for epoch in range(num_epochs):
        print(epoch)
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)#, non_blocking=True)
            labels = labels.to(device)#, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            print(epoch)
        avg_train_loss = running_loss / len(train_loader)
        print("test1")
        model.eval()
        print("test2")
        val_loss = 0.0
        correct, total = 0, 0
        print("test1")
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                print("validation prediction was"+str(predicted == labels))
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100.0 * correct / total if total > 0 else 0.0

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    if os.path.exists("checkpoint.pt"):
        model.load_state_dict(torch.load("checkpoint.pt", map_location=device))

    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    return model



if __name__ == "__main__":
    train_model(num_epochs=30, lr=1e-4, weight_decay=1e-4)
