import torch
from siamese_model import SiameseNetwork
from preprocessing import preprocess_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseNetwork().to(device)
model.load_state_dict(torch.load("signature_model.pth", map_location=device))
model.eval()


def verify_signature(img1_path, img2_path):

    img1 = preprocess_image(img1_path)
    img2 = preprocess_image(img2_path)

    img1 = torch.tensor(img1).float()
    img2 = torch.tensor(img2).float()

    # Ensure channel exists
    if len(img1.shape) == 2:
        img1 = img1.unsqueeze(-1)
    if len(img2.shape) == 2:
        img2 = img2.unsqueeze(-1)

    img1 = img1.permute(2, 0, 1).unsqueeze(0).to(device)
    img2 = img2.permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        out1, out2 = model(img1, img2)
        distance = torch.nn.functional.pairwise_distance(out1, out2)

    return distance.item()