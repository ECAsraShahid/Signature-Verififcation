import torch
import os
import random
import numpy as np
import matplotlib.pyplot as plt

from siamese_model import SiameseNetwork
from preprocessing import preprocess_image


#  Device (GPU support)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


#  Load model
model = SiameseNetwork().to(device)
model.load_state_dict(torch.load("signature_model.pth", map_location=device))
model.eval()


#  Verify function
def verify_signature(img1_path, img2_path):

    img1 = preprocess_image(img1_path)
    img2 = preprocess_image(img2_path)

    img1 = torch.tensor(img1).float().permute(2, 0, 1).unsqueeze(0).to(device)
    img2 = torch.tensor(img2).float().permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        out1, out2 = model(img1, img2)
        distance = torch.nn.functional.pairwise_distance(out1, out2)

    return distance.item()


#  Load test dataset
def load_test_images(base_path):

    data = {}

    for folder in os.listdir(base_path):

        folder_path = os.path.join(base_path, folder)

        if not os.path.isdir(folder_path):
            continue

        if "_forg" in folder:
            person = folder.replace("_forg", "")
        else:
            person = folder

        if person not in data:
            data[person] = {"genuine": [], "forged": []}

        for img in os.listdir(folder_path):
            if img.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(folder_path, img)

                if "_forg" in folder:
                    data[person]["forged"].append(img_path)
                else:
                    data[person]["genuine"].append(img_path)

    return data


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":

    # Correct path
    test_data = load_test_images("dataset/dataset_split/test")

    genuine_distances = []
    forged_distances = []

    print("\nCollecting distances...\n")

    for person in test_data:

        genuine = test_data[person]["genuine"]
        forged = test_data[person]["forged"]

        #  Genuine pairs (ALL combinations)
        for i in range(len(genuine)):
            for j in range(i + 1, len(genuine)):
                dist = verify_signature(genuine[i], genuine[j])
                genuine_distances.append(dist)

        #  Genuine vs Forged
        for g in genuine:
            if forged:
                f = random.choice(forged)
                dist = verify_signature(g, f)
                forged_distances.append(dist)

    # Convert to numpy
    g = np.array(genuine_distances)
    f = np.array(forged_distances)

    # -------------------------
    # THRESHOLD
    # -------------------------
    threshold = (g.mean() + f.mean()) / 2
    print("\nThreshold:", threshold)

    # -------------------------
    # CONFUSION MATRIX
    # -------------------------
    TP = FP = FN = TN = 0

    # Genuine (should be SAME → distance small)
    for dist in g:
        if dist < threshold:
            TP += 1
        else:
            FN += 1

    # Forged (should be DIFFERENT → distance large)
    for dist in f:
        if dist < threshold:
            FP += 1
        else:
            TN += 1

    total = TP + TN + FP + FN

    # -------------------------
    # METRICS
    # -------------------------
    accuracy = (TP + TN) / total
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)

    print("\nConfusion Matrix:")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

    print("\nMetrics:")
    print("Accuracy :", accuracy * 100)
    print("Precision:", precision * 100)
    print("Recall   :", recall * 100)

    # -------------------------
    # GRAPH 1: METRICS BAR
    # -------------------------
    metrics = [accuracy * 100, precision * 100, recall * 100]
    labels = ["Accuracy", "Precision", "Recall"]

    plt.figure()
    plt.bar(labels, metrics)
    plt.title("Model Performance Metrics")
    plt.ylabel("Percentage")
    plt.show()

    # -------------------------
    # GRAPH 2: DISTANCE DISTRIBUTION
    # -------------------------
    plt.figure()
    plt.hist(g, bins=50, alpha=0.7, label="Genuine")
    plt.hist(f, bins=50, alpha=0.7, label="Forged")
    plt.axvline(threshold, linestyle='dashed', linewidth=2, label="Threshold")
    plt.legend()
    plt.title("Distance Distribution")
    plt.xlabel("Distance")
    plt.ylabel("Frequency")
    plt.show()