"""训练 FactorJoin 模型在 ErgastF1 数据集上。"""

import os
import sys

code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code_dir)

from Evaluation.training import train_one_stats


def main():
    data_root = os.environ.get("HEDGECE_DATA_ROOT") or os.path.abspath(
        os.path.join(base_dir, "..", "..", "..", "..", "..", "datas", "datas")
    )
    data_path = os.path.join(data_root, "datasets", "ergastf1", "{}.csv")
    model_folder = os.path.join(base_dir, "models")

    os.makedirs(model_folder, exist_ok=True)

    print(f"data_path: {data_path}")
    print(f"model_folder: {model_folder}")

    print("\nTraining FactorJoin on ErgastF1 (official n_dim_dist=2, n_bins=200, greedy, get_bin_means=False)...")
    train_one_stats(
        dataset="ergastf1",
        data_path=data_path,
        model_folder=model_folder,
        n_dim_dist=2,
        n_bins=200,
        bucket_method="greedy",
        save_bucket_bins=False,
        get_bin_means=False,
        seed=42,
        validate=False
    )
    print("Training completed!")


if __name__ == "__main__":
    main()
