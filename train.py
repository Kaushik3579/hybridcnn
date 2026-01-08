import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleCNNDetector
from dataset import get_dataloaders

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    train_loader, val_loader, classes = get_dataloaders("datasets/road")
    num_classes = len(classes)

    model = SimpleCNNDetector(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss:.4f}")

    torch.save(model.state_dict(), "model.pth")
    print("Model trained and saved as model.pth")

if __name__ == "__main__":
    main()
