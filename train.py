import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from siamese_model import SiameseNetwork
from dataset_loader import load_dataset
from pair_dataset import SignaturePairDataset


#  Device (GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


#  Load dataset
dataset = load_dataset("dataset/dataset_split/train")

#  Dataset
train_dataset = SignaturePairDataset(dataset)

print("Total training pairs:", len(train_dataset))


#  DataLoader (FASTER)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,   #  speed boost
    pin_memory=True  #  better for GPU
)


#  Model
model = SiameseNetwork().to(device)


#  Contrastive Loss
class ContrastiveLoss(nn.Module):

    def __init__(self, margin=2.0):
        super().__init__()
        self.margin = margin

    def forward(self, out1, out2, label):

        distance = torch.nn.functional.pairwise_distance(out1, out2)

        loss = torch.mean(
            (1 - label) * torch.pow(distance, 2) +
            label * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        )

        return loss


criterion = ContrastiveLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


#  Training
epochs = 25
best_loss = float("inf")

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch_idx, (img1, img2, label) in enumerate(train_loader):

        #  Move to GPU
        img1 = img1.to(device)
        img2 = img2.to(device)
        label = label.to(device)

        optimizer.zero_grad()

        out1, out2 = model(img1, img2)

        loss = criterion(out1, out2, label)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        #  Progress print (important)
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)}")

    avg_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

    #  Save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "signature_model.pth")
        print(" Best model updated")

print(" Training completed.")