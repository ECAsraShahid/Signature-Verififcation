import torch
import random
from torch.utils.data import Dataset
from preprocessing import preprocess_image


class SignaturePairDataset(Dataset):

    def __init__(self, dataset):
        self.dataset = dataset
        self.persons = list(dataset.keys())

        self.pairs = []
        self.labels = []

        self.generate_pairs()

    def generate_pairs(self):

        for person in self.persons:

            genuine = self.dataset[person]["genuine"]
            forged = self.dataset[person]["forged"]

            #  1. Positive pairs (same person)
            for i in range(len(genuine)):
                for j in range(i + 1, len(genuine)):
                    self.pairs.append((genuine[i], genuine[j]))
                    self.labels.append(0)

            #  2. Negative pairs (genuine vs forged)
            for g in genuine:
                for f in forged[:4]:
                    self.pairs.append((g, f))
                    self.labels.append(1)

            #  3. Negative pairs (different person - LIMITED)
            other_people = random.sample(self.persons, min(5, len(self.persons)))

            for other_person in other_people:
                if other_person == person:
                    continue

                other_genuine = self.dataset[other_person]["genuine"]

                for g1 in genuine:
                    for g2 in other_genuine[:2]:   # limit pairs
                        self.pairs.append((g1, g2))
                        self.labels.append(1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        img1_path, img2_path = self.pairs[idx]

        img1 = preprocess_image(img1_path)
        img2 = preprocess_image(img2_path)

        img1 = torch.tensor(img1).float().permute(2, 0, 1)
        img2 = torch.tensor(img2).float().permute(2, 0, 1)

        label = torch.tensor(self.labels[idx]).float()

        return img1, img2, label