import pandas as pd
import numpy as np


def generate_cv_csv(filename="synthetic_images.csv", num_samples=10, img_size=224):
    """
    Generates a CSV where each row is a flattened 224x224x3 image.
    Total columns: (224 * 224 * 3) + 1 (label)
    """
    print(f"Generating {num_samples} synthetic images...")

    # 1. Create random pixel data (0-255)
    # Shape: (Samples, Pixels)
    num_pixels = img_size * img_size * 3
    pixel_data = np.random.randint(0, 256, size=(num_samples, num_pixels))

    # 2. Create labels (e.g., 0, 1, 2 for 3 classes)
    labels = np.random.randint(0, 3, size=(num_samples, 1))

    # 3. Combine into one matrix
    dataset = np.hstack([pixel_data, labels])

    # 4. Create Column Names
    columns = [f"pixel_{i}" for i in range(num_pixels)] + ["label"]

    # 5. Save to CSV
    df = pd.DataFrame(dataset, columns=columns)
    df.to_csv(filename, index=False)

    print(f"Successfully saved to {filename}")
    print(f"File Shape: {df.shape}")


if __name__ == "__main__":
    generate_cv_csv()
