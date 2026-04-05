"""Download MONAI bundle and MSD Spleen dataset."""

import argparse
import os


def download_bundles(bundle_dir: str = "./bundles") -> None:
    from monai.bundle import download

    os.makedirs(bundle_dir, exist_ok=True)

    bundles = [
        "spleen_ct_segmentation",
    ]
    for name in bundles:
        print(f"Downloading {name}...")
        download(name=name, bundle_dir=bundle_dir)
    print("All bundles downloaded.")


def download_datasets(data_dir: str = "./data/msd") -> None:
    from monai.apps import DecathlonDataset

    os.makedirs(data_dir, exist_ok=True)

    tasks = ["Task09_Spleen"]
    for task in tasks:
        print(f"Downloading {task}...")
        DecathlonDataset(
            root_dir=data_dir,
            task=task,
            section="validation",
            download=True,
        )
    print("All datasets downloaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MONAI bundle and MSD Spleen dataset")
    parser.add_argument("--bundles-only", action="store_true", help="Download bundles only")
    parser.add_argument("--datasets-only", action="store_true", help="Download datasets only")
    parser.add_argument("--bundle-dir", default="./bundles")
    parser.add_argument("--data-dir", default="./data/msd")
    args = parser.parse_args()

    if args.datasets_only:
        download_datasets(args.data_dir)
    elif args.bundles_only:
        download_bundles(args.bundle_dir)
    else:
        download_bundles(args.bundle_dir)
        download_datasets(args.data_dir)
