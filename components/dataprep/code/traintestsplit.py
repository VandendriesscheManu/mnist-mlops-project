import argparse
import os
import numpy as np
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing mnist_raw.npz")
    parser.add_argument("--train_dir", type=str, required=True, help="Output train folder")
    parser.add_argument("--val_dir", type=str, required=True, help="Output val folder")
    parser.add_argument("--test_dir", type=str, required=True, help="Output test folder")
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.train_dir, exist_ok=True)
    os.makedirs(args.val_dir, exist_ok=True)
    os.makedirs(args.test_dir, exist_ok=True)

    raw_path = os.path.join(args.input_dir, "mnist_raw.npz")
    data = np.load(raw_path)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test  = data["X_test"]
    y_test  = data["y_test"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=y_train
    )

    np.savez_compressed(os.path.join(args.train_dir, "train.npz"), X=X_tr, y=y_tr)
    np.savez_compressed(os.path.join(args.val_dir, "val.npz"), X=X_val, y=y_val)
    np.savez_compressed(os.path.join(args.test_dir, "test.npz"), X=X_test, y=y_test)

    print("Saved:")
    print(f"  Train: {X_tr.shape}")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")

if __name__ == "__main__":
    main()
