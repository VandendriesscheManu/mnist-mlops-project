import argparse
import os
import numpy as np
from torchvision import datasets
from torchvision.transforms import ToTensor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True, help="Output folder path")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Download MNIST via torchvision
    train = datasets.MNIST(root="data", train=True, download=True, transform=ToTensor())
    test  = datasets.MNIST(root="data", train=False, download=True, transform=ToTensor())

    # Convert naar numpy arrays
    X_train = train.data.numpy()        # (60000, 28, 28) uint8
    y_train = train.targets.numpy()     # (60000,)
    X_test  = test.data.numpy()
    y_test  = test.targets.numpy()

    # Normalize to [0,1] float32
    X_train = (X_train / 255.0).astype(np.float32)
    X_test  = (X_test / 255.0).astype(np.float32)

    # Save as .npz
    out_path = os.path.join(args.output_dir, "mnist_raw.npz")
    np.savez_compressed(out_path,
                        X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test)

    print(f"Saved dataset to: {out_path}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

if __name__ == "__main__":
    main()
