"""训练 FactorJoin 模型（带 BN）用于 IMDB-light 数据集。"""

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
    data_path = os.path.join(data_root, "datasets", "imdb", "{}.csv")
    model_folder = os.path.join(base_dir, "models")
    workload_path = os.path.join(data_root, "workloads", "test", "imdb", "workloads.sql")

    os.makedirs(model_folder, exist_ok=True)

    print(f"data_path: {data_path}")
    print(f"model_folder: {model_folder}")
    print(f"workload_path: {workload_path}")

    print("\nTraining FactorJoin on imdb-light (official n_dim_dist=2, n_bins=200, fixed_start_key, get_bin_means=True)...")
    train_one_stats(
        dataset="imdb-light",
        data_path=data_path,
        model_folder=model_folder,
        n_dim_dist=2,
        n_bins=200,
        bucket_method="fixed_start_key",
        save_bucket_bins=False,
        get_bin_means=True,
        seed=42,
        validate=False
    )
    print("Training completed!")

if __name__ == "__main__":
    main()
