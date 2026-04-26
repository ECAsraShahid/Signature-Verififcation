import os

VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp")

def load_dataset(dataset_path):

    dataset = {}

    for folder in os.listdir(dataset_path):

        folder_path = os.path.join(dataset_path, folder)

        if not os.path.isdir(folder_path):
            continue

        if "_forg" in folder:
            person_id = folder.replace("_forg", "")
        else:
            person_id = folder

        if person_id not in dataset:
            dataset[person_id] = {"genuine": [], "forged": []}

        for img in os.listdir(folder_path):
            if img.lower().endswith(VALID_EXT):

                img_path = os.path.join(folder_path, img)

                if "_forg" in folder:
                    dataset[person_id]["forged"].append(img_path)
                else:
                    dataset[person_id]["genuine"].append(img_path)

    return dataset