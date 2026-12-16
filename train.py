
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
import kagglehub

from collections import Counter
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms, models
from sklearn.utils.class_weight import compute_class_weight

from metrics import (
    validate,
    test_model,
    show_predictions,
    plot_metrics,
    per_class_accuracy,
    save_metrics_to_file,
    plot_confusion_matrix
)


# ============================================================
# 1. DATASET INSPECTION
# ============================================================

def inspect_dataset(dataset, name):

    counts = Counter(dataset.targets)

    print(f"\n{name} Dataset")
    print("-" * 35)
    print(f"Total images: {len(dataset)}")

    for class_name, class_idx in dataset.class_to_idx.items():

        count = counts[class_idx]
        percentage = 100 * count / len(dataset)

        print(
            f"{class_name:15s}: "
            f"{count:5d} images ({percentage:.2f}%)"
        )


def display_samples(dataset, num_images=12):

    indices = random.sample(
        range(len(dataset)),
        num_images
    )

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    for ax, idx in zip(axes.flat, indices):

        image, label = dataset[idx]

        # Undo ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        image = image.numpy().transpose(1, 2, 0)
        image = image * std + mean
        image = np.clip(image, 0, 1)

        ax.imshow(image)
        ax.set_title(dataset.classes[label])
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# ============================================================
# 2. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training"):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ============================================================
# 3. MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Setup Results Directory
    # --------------------------------------------------------

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # --------------------------------------------------------
    # Download Dataset
    # --------------------------------------------------------

    os.environ["KAGGLEHUB_CACHE"] = "./data"

    path = kagglehub.dataset_download(
        "fuyadhasanbhoyan/knee-osteoarthritis-classification-224224"
    )

    print(f"Dataset path: {path}")

    # --------------------------------------------------------
    # Define Transformations
    # --------------------------------------------------------

    transform_train = transforms.Compose([

        transforms.Lambda(lambda x: x.convert("RGB")),

        transforms.Resize((224, 224)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05)
        ),

        transforms.ColorJitter(brightness=0.2),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    transform_valid_test = transforms.Compose([

        transforms.Lambda(lambda x: x.convert("RGB")),

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --------------------------------------------------------
    # Initialize Datasets
    # --------------------------------------------------------

    train_path = os.path.join(
        path,
        "Knee Osteoarthritis Classification",
        "train"
    )

    test_path = os.path.join(
        path,
        "Knee Osteoarthritis Classification",
        "test"
    )

    val_path = os.path.join(
        path,
        "Knee Osteoarthritis Classification",
        "val"
    )

    train_dataset = ImageFolder(
        train_path,
        transform=transform_train
    )

    test_dataset = ImageFolder(
        test_path,
        transform=transform_valid_test
    )

    val_dataset = ImageFolder(
        val_path,
        transform=transform_valid_test
    )

    # Verify class mappings
    print("\nClass mappings:")

    print("Train:", train_dataset.class_to_idx)
    print("Validation:", val_dataset.class_to_idx)
    print("Test:", test_dataset.class_to_idx)

    # Inspect dataset distributions
    inspect_dataset(train_dataset, "Training")
    inspect_dataset(val_dataset, "Validation")
    inspect_dataset(test_dataset, "Testing")

    # Display sample images
    display_samples(train_dataset)

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    batch_size = 16

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = train_dataset.classes

    print(f"\nClasses ({len(class_names)}): {class_names}")

    # --------------------------------------------------------
    # Device Setup
    # --------------------------------------------------------

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"\nUsing device: {device}")

    # --------------------------------------------------------
    # Model Setup: EfficientNetV2-S
    # --------------------------------------------------------

    model = models.efficientnet_v2_s(
        weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
    )

    num_ftrs = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, len(class_names))
    )

    model = model.to(device)

    # --------------------------------------------------------
    # Class Weights and Optimization
    # --------------------------------------------------------

    targets = train_dataset.targets

    class_labels = np.unique(targets)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_labels,
        y=targets
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float
    ).to(device)

    print("\nClass weights:", class_weights)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-3
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.1
    )

    # --------------------------------------------------------
    # Training Configuration
    # --------------------------------------------------------

    num_epochs = 10

    train_losses = []
    val_losses = []

    train_accuracies = []
    val_accuracies = []

    # --------------------------------------------------------
    # BEST CHECKPOINT TRACKING
    # --------------------------------------------------------

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    best_model_path = os.path.join(
        results_dir,
        "best_model.pth"
    )

    print("\nStarting Training...")

    # --------------------------------------------------------
    # Training Loop
    # --------------------------------------------------------

    for epoch in range(num_epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        print(
            f"\nEpoch {epoch + 1}/{num_epochs}: "
            f"Train Loss={train_loss:.4f}, "
            f"Train Acc={train_accuracy:.2f}%, "
            f"Val Loss={val_loss:.4f}, "
            f"Val Acc={val_accuracy:.2f}%"
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        is_best = (
            val_accuracy > best_val_accuracy
            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        )

        if is_best:

            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_loss": best_val_loss
                },
                best_model_path
            )

            print(
                f"\nBest checkpoint saved!"
                f"\nEpoch: {best_epoch}"
                f"\nValidation Accuracy: {best_val_accuracy:.2f}%"
                f"\nValidation Loss: {best_val_loss:.4f}"
            )

        scheduler.step()

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("LOADING BEST MODEL CHECKPOINT")
    print("=" * 50)

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Best Epoch: {checkpoint['epoch']}")
    print(
        f"Best Validation Accuracy: "
        f"{checkpoint['best_val_accuracy']:.2f}%"
    )
    print(
        f"Best Validation Loss: "
        f"{checkpoint['best_val_loss']:.4f}"
    )

    # Save the best model weights under the original filename too
    model_save_path = os.path.join(
        results_dir,
        "knee_osteoarthritis_efficientnet.pth"
    )

    torch.save(
        model.state_dict(),
        model_save_path
    )

    print(f"\nBest model weights saved to {model_save_path}")

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating Best Model on Test Set...")

    final_test_acc, macro_f1 = test_model(
        model,
        test_loader,
        device,
        class_names=class_names
    )

    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"Macro F1 Score: {macro_f1:.4f}")

    # --------------------------------------------------------
    # PER-CLASS TEST ACCURACY
    # --------------------------------------------------------

    print("\nCalculating Per-Class Test Accuracy...")

    class_acc_dict = per_class_accuracy(
        model,
        test_loader,
        device,
        num_classes=len(class_names)
    )

    # Convert Class_0, Class_1, etc. into actual class names
    class_acc_named = {
        class_names[int(key.split("_")[1])]: value
        for key, value in class_acc_dict.items()
    }

    for cls, acc in class_acc_named.items():
        print(f"{cls}: {acc}%")

    # --------------------------------------------------------
    # COMPILE FINAL METRICS
    # --------------------------------------------------------

    final_metrics = {

        "best_epoch": best_epoch,

        "best_val_accuracy_percent": round(
            best_val_accuracy, 2
        ),

        "best_val_loss": round(
            best_val_loss, 4
        ),

        "final_test_accuracy_percent": round(
            final_test_acc, 2
        ),

        "macro_f1_score": round(
            macro_f1, 4
        ),

        "per_class_test_accuracy_percent": class_acc_named
    }

    metrics_path = os.path.join(
        results_dir,
        "final_metrics.json"
    )

    save_metrics_to_file(
        final_metrics,
        metrics_path
    )

    # --------------------------------------------------------
    # GENERATE VISUALIZATIONS
    # --------------------------------------------------------

    print("\nGenerating and Saving Visualizations...")

    plot_metrics(
        train_losses,
        val_losses,
        train_accuracies,
        val_accuracies,
        num_epochs,
        save_path=os.path.join(
            results_dir,
            "learning_curves.png"
        )
    )

    show_predictions(
        model,
        test_loader,
        device,
        class_names,
        save_path=os.path.join(
            results_dir,
            "prediction_samples.png"
        )
    )

    plot_confusion_matrix(
        model,
        test_loader,
        device,
        class_names,
        save_path=os.path.join(
            results_dir,
            "confusion_matrix.png"
        )
    )

    print("\nExperiment completed successfully.")

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
    print(f"Test accuracy: {final_test_acc:.2f}%")
    print(f"Test macro F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
