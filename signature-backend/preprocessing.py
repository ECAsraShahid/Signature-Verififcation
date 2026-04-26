import cv2
import numpy as np

IMG_SIZE = (220, 155)

def preprocess_image(image_path):

    # read image
    img = cv2.imread(image_path)
    # check if image loaded
    if img is None:
        raise ValueError(f"Image not found or cannot be read: {image_path}")

    # convert to grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # resize
    img = cv2.resize(img, IMG_SIZE)

    # normalize
    img = img / 255.0

    # add channel dimension
    img = np.expand_dims(img, axis=-1)

    return img


if __name__ == "__main__":
    

    from dataset_loader import load_dataset

    dataset = load_dataset("../dataset")

    sample_person = list(dataset.keys())[0]

    sample_image = dataset[sample_person]["genuine"][0]

    processed = preprocess_image(sample_image)

    print("Processed shape:", processed.shape)