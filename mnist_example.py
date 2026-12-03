
import torch
from torchvision import datasets, transforms
from torch import nn

# Load dataset
train = datasets.MNIST("data", train=True, download=True,
                       transform=transforms.ToTensor())

loader = torch.utils.data.DataLoader(train, batch_size=64)

# Create model
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

# Training
for epoch in range(3):
    for images, labels in loader:

        output = model(images)
        loss = loss_fn(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch + 1, "Loss:", loss.item())

print("Training finished!")
