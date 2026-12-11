from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
HDF5_PATH = ROOT_DIR / "data" / "raw" / "512x512.hdf5"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = []


with h5py.File(HDF5_PATH, "r") as f:

    total_samples = len(f.keys())

    for index, key in enumerate(f.keys(), start=1):

        group = f[key]

        has_pre = "pre_fire" in group
        has_post = "post_fire" in group
        has_mask = "mask" in group

        pre_zero_ratio = np.nan
        post_zero_ratio = np.nan
        burned_ratio = np.nan
        valid_mask = False

        if has_pre:
            pre = group["pre_fire"][:]

            pre_zero_ratio = np.mean(
                np.all(pre == 0, axis=-1)
            )

        if has_post:
            post = group["post_fire"][:]

            post_zero_ratio = np.mean(
                np.all(post == 0, axis=-1)
            )

        if has_mask:
            mask = group["mask"][:].squeeze()

            valid_mask = np.isin(mask, [0, 1]).all()

            if valid_mask:
                burned_ratio = np.mean(mask == 1)

        results.append({
            "sample_id": key,
            "uuid": key.rsplit("_", 1)[0],
            "has_pre": has_pre,
            "has_post": has_post,
            "has_mask": has_mask,
            "pre_zero_ratio": pre_zero_ratio,
            "post_zero_ratio": post_zero_ratio,
            "valid_mask": valid_mask,
            "burned_ratio": burned_ratio
        })

        if index % 50 == 0 or index == total_samples:
            print(f"Processed: {index}/{total_samples}")


df = pd.DataFrame(results)

df["valid_sample"] = (
    df["has_pre"]
    & df["has_post"]
    & df["has_mask"]
    & df["valid_mask"]
    & (df["pre_zero_ratio"] <= 0.01)
    & (df["post_zero_ratio"] <= 0.01)
)

valid_df = df[df["valid_sample"]].copy()

pilot_df = valid_df[
    valid_df["burned_ratio"].between(0.10, 0.70)
].copy()

pilot_df = pilot_df.sort_values(
    "burned_ratio",
    ascending=False
)


print("\nDataset Summary\n")

print("Total samples:", len(df))
print("Unique UUIDs:", df["uuid"].nunique())

print("Missing pre-fire:", (~df["has_pre"]).sum())
print("Missing post-fire:", (~df["has_post"]).sum())
print("Missing masks:", (~df["has_mask"]).sum())

print(
    "Completely black pre-fire:",
    (df["pre_zero_ratio"] == 1).sum()
)

print(
    "Completely black post-fire:",
    (df["post_zero_ratio"] == 1).sum()
)

print("Valid samples:", len(valid_df))
print("Rejected samples:", len(df) - len(valid_df))
print("Valid unique UUIDs:", valid_df["uuid"].nunique())


print("\nBurned Area Distribution\n")

bins = [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]

labels = [
    "0-1%",
    "1-5%",
    "5-10%",
    "10-25%",
    "25-50%",
    "50-75%",
    "75-100%"
]

distribution = pd.cut(
    valid_df["burned_ratio"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(distribution.value_counts().sort_index())


print("\nPilot Candidates\n")

print("Candidate samples:", len(pilot_df))
print("Candidate unique UUIDs:", pilot_df["uuid"].nunique())

print(
    pilot_df[
        ["sample_id", "burned_ratio",
         "pre_zero_ratio", "post_zero_ratio"]
    ].head(15).to_string(index=False)
)


df.to_csv(
    OUTPUT_DIR / "dataset_quality.csv",
    index=False
)

valid_df.to_csv(
    OUTPUT_DIR / "valid_samples.csv",
    index=False
)

pilot_df.to_csv(
    OUTPUT_DIR / "pilot_candidates.csv",
    index=False
)

print("\nAnalysis completed.")