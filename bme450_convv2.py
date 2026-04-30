import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import kagglehub


# Download latest version
path = kagglehub.dataset_download("vyombhatia/the-three-hair-types")

print("Path to dataset files:", path)

data_dir = path # Will access the data to be trained, using the path from the first cell

# Define transforms for training and testing
# Using ImageNet's mean and std dev, which are common for pre-trained models.
# For optimal performance, you could calculate these from your specific dataset.
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((384, 384)), # Consistent image size
    transforms.RandomHorizontalFlip(), # Data augmentation
    transforms.RandomRotation(10), # Data augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std) # Normalization
])

test_transform = transforms.Compose([
    transforms.Resize((384, 384)), # Consistent image size
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std) # Normalization
])

# Load the full dataset first to get class names and indices for splitting
base_dataset_for_split = datasets.ImageFolder(
    root=data_dir,
    transform=transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()]) # Basic transform for splitting
)

# Determine the number of classes dynamically
num_classes = len(base_dataset_for_split.classes)
print(f"Detected {num_classes} classes: {base_dataset_for_split.classes}")

# Split the dataset into training and testing sets (e.g., 90% train, 10% test)
train_size = int(0.9 * len(base_dataset_for_split))
test_size = len(base_dataset_for_split) - train_size

# Get random indices for the split
train_indices, test_indices = random_split(range(len(base_dataset_for_split)), [train_size, test_size])

# Create separate datasets for training and testing, applying respective transforms
train_custom_dataset_full = datasets.ImageFolder(root=data_dir, transform=train_transform)
test_custom_dataset_full = datasets.ImageFolder(root=data_dir, transform=test_transform)

train_custom_data = torch.utils.data.Subset(train_custom_dataset_full, train_indices)
test_custom_data = torch.utils.data.Subset(test_custom_dataset_full, test_indices)

# Create DataLoaders for your custom dataset
batch_size = 16
train_custom_dataloader = DataLoader(train_custom_data, batch_size=batch_size, shuffle=True)
test_custom_dataloader = DataLoader(test_custom_data, batch_size=batch_size, shuffle=False)

print(f"Custom Training samples: {len(train_custom_data)}")
print(f"Custom Test samples: {len(test_custom_data)}")


def train_loop(dataloader, model, loss_fn, optimizer, device):
    size = len(dataloader.dataset)
    model.train() # Set model to training mode
    total_train_loss = 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device) # Move data to device

        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    avg_train_loss = total_train_loss / len(dataloader)
    return avg_train_loss


def test_loop(dataloader, model, loss_fn, device):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    model.eval() # Set model to evaluation mode

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device) # Move data to device
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    accuracy = correct / size
    print(f"Test Error: \n Accuracy: {(100*accuracy):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return test_loss, accuracy

# --- Device configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

batch_size = 16 # Use the same batch size as defined in the custom dataset loading cell

loss_fn = nn.CrossEntropyLoss()
import matplotlib.pyplot as plt
import numpy as np

def show_test_results(dataloader, model, class_names, num_images=6, device=device):
    model.eval() # Set model to evaluation mode
    images_shown = 0

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    fig.suptitle('Test Results', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    with torch.no_grad():
        for X, y in dataloader:
            for i in range(len(X)):
                if images_shown >= num_images:
                    break

                image = X[i]
                true_label = class_names[y[i].item()]

                # Get prediction
                # Move individual image to device before inference
                output = model(image.unsqueeze(0).to(device))
                predicted_label = class_names[output.argmax(1).item()]
                correct = predicted_label == true_label

                # Plot image
                ax = axes[images_shown]
                # Denormalize image for display if normalized
                # For ImageNet normalization: img = img * std + mean
                img_display = image.cpu().numpy().transpose((1, 2, 0))
                img_display = std * img_display + mean
                img_display = np.clip(img_display, 0, 1)
                ax.imshow(img_display)
                ax.axis('off')

                # Green title = correct, Red = wrong
                color = 'green' if correct else 'red'
                ax.set_title(
                    f'True: {true_label}\nPred: {predicted_label}\n{"✓ Correct" if correct else "✗ Wrong"}',
                    color=color,
                    fontsize=10
                )
                images_shown += 1

    plt.tight_layout()
    plt.savefig('test_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Test results saved as 'test_results.png'")

import torchvision.models as models

# Load a pre-trained ResNet18 model
resnet_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Modify the final classification layer to match our number of classes
# The input features to the final layer of ResNet18 is 512
num_ftrs = resnet_model.fc.in_features
resnet_model.fc = nn.Linear(num_ftrs, num_classes)

# Move the model to the appropriate device (GPU if available)
resnet_model = resnet_model.to(device)

print("ResNet18 model loaded and adapted for", num_classes, "classes.")
print(resnet_model)

# Use the custom DataLoaders created above
train_dataloader = train_custom_dataloader
test_dataloader = test_custom_dataloader

# Two-stage training configuration
stage1_epochs = 8   # Freeze backbone, train head
stage2_epochs = 12  # Unfreeze backbone, fine-tune
total_epochs = stage1_epochs + stage2_epochs

# Lists to store metrics for the ResNet model
train_losses_resnet = []
test_losses_resnet = []
test_accuracies_resnet = []

print("Starting two-stage training for ResNet18 model...")
print(f"Stage 1: Freeze backbone for {stage1_epochs} epochs (lr=0.01)")
print(f"Stage 2: Unfreeze backbone for {stage2_epochs} epochs (lr=1e-4)")

# ===== STAGE 1: Freeze backbone, train only classification head =====
for param in resnet_model.parameters():
    param.requires_grad = False
for param in resnet_model.fc.parameters():
    param.requires_grad = True

optimizer_resnet = optim.Adam(resnet_model.fc.parameters(), lr=0.01)
scheduler_resnet = optim.lr_scheduler.ReduceLROnPlateau(optimizer_resnet, mode='min', factor=0.1, patience=3)

for t in range(stage1_epochs):
    print(f"Epoch {t+1}/{total_epochs} (Stage 1 - Frozen Backbone)")
    avg_train_loss_resnet = train_loop(train_dataloader, resnet_model, loss_fn, optimizer_resnet, device)
    test_loss_resnet, test_accuracy_resnet = test_loop(test_dataloader, resnet_model, loss_fn, device)
    scheduler_resnet.step(test_loss_resnet)

    train_losses_resnet.append(avg_train_loss_resnet)
    test_losses_resnet.append(test_loss_resnet)
    test_accuracies_resnet.append(test_accuracy_resnet)

print(f"\nStage 1 Complete! Best test accuracy: {max(test_accuracies_resnet):.4f}")

# ===== STAGE 2: Unfreeze backbone for fine-tuning =====
print(f"\nTransitioning to Stage 2: Unfreezing backbone for fine-tuning...")
for param in resnet_model.parameters():
    param.requires_grad = True

# Create new optimizer with all parameters
optimizer_resnet = optim.Adam(resnet_model.parameters(), lr=1e-4)
scheduler_resnet = optim.lr_scheduler.ReduceLROnPlateau(optimizer_resnet, mode='min', factor=0.1, patience=3)

for t in range(stage2_epochs):
    epoch_num = stage1_epochs + t + 1
    print(f"Epoch {epoch_num}/{total_epochs} (Stage 2 - Unfrozen Backbone)")
    avg_train_loss_resnet = train_loop(train_dataloader, resnet_model, loss_fn, optimizer_resnet, device)
    test_loss_resnet, test_accuracy_resnet = test_loop(test_dataloader, resnet_model, loss_fn, device)
    scheduler_resnet.step(test_loss_resnet)

    train_losses_resnet.append(avg_train_loss_resnet)
    test_losses_resnet.append(test_loss_resnet)
    test_accuracies_resnet.append(test_accuracy_resnet)

print(f"\nResNet18 Two-Stage Training Done!")
print(f"Final test accuracy: {test_accuracies_resnet[-1]:.4f}")
print(f"Best test accuracy: {max(test_accuracies_resnet):.4f}")

torch.save({
    "model_state_dict": resnet_model.state_dict(),
    "num_classes": num_classes,
    "class_names": base_dataset_for_split.classes,
}, "resnet18_finetuned.pth")

show_test_results(test_dataloader, resnet_model, base_dataset_for_split.classes, device=device)

epochs_range = range(1, total_epochs + 1)

plt.figure(figsize=(15, 6))

# Plotting Training Loss
plt.subplot(1, 3, 1)
plt.plot(epochs_range, train_losses_resnet, label='ResNet18 Training Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plotting Test Loss
plt.subplot(1, 3, 2)
plt.plot(epochs_range, test_losses_resnet, label='ResNet18 Test Loss')
plt.title('Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plotting Test Accuracy
plt.subplot(1, 3, 3)
plt.plot(epochs_range, test_accuracies_resnet, label='ResNet18 Test Accuracy', color='red')
plt.title('Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
print("Comparison plots for both models have been generated.")