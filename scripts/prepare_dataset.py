from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

SOURCE_PATH = ROOT_DIR / "data" / "processed" / "valid_samples.csv"

OUTPUT_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_candidates.csv"
)

RESULTS_DIR = ROOT_DIR / "results" / "dataset_preparation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_SAMPLES = 200
MIN_BURNED_RATIO = 0.01


dataset = pd.read_csv(SOURCE_PATH)

assert dataset["sample_id"].is_unique
assert dataset["burned_ratio"].notna().all()
assert dataset["burned_ratio"].between(0, 1).all()

dataset = (
    dataset.sort_values("sample_id")
    .reset_index(drop=True)
)

print("Source:", SOURCE_PATH)
print("Total valid samples:", len(dataset))
print("Unique UUIDs:", dataset["uuid"].nunique())


# Retain samples with at least 1% burned area.
positive_samples = dataset.loc[
    dataset["burned_ratio"] >= MIN_BURNED_RATIO
].copy()

low_burned_samples = dataset.loc[
    dataset["burned_ratio"] < MIN_BURNED_RATIO
].copy()

print("\nBurned Area Groups\n")

print("Burned ratio >= 1%:", len(positive_samples))
print("Burned ratio < 1%:", len(low_burned_samples))

remaining_samples = TARGET_SAMPLES - len(positive_samples)

if remaining_samples < 0:

    raise ValueError(
        "Positive sample count exceeds the target dataset size."
    )

if remaining_samples > len(low_burned_samples):

    raise ValueError(
        "Not enough samples to reach the target dataset size."
    )


# Randomly sample regions with less than 1% burned area.
selected_low_burned = low_burned_samples.sample(
    n=remaining_samples,
    random_state=RANDOM_STATE,
    replace=False
).copy()

positive_samples["selection_method"] = (
    "all_samples_above_1_percent"
)

selected_low_burned["selection_method"] = (
    "random_samples_below_1_percent"
)

selected_dataset = pd.concat(
    [positive_samples, selected_low_burned],
    ignore_index=True
)

selected_dataset = (
    selected_dataset.sort_values("sample_id")
    .reset_index(drop=True)
)

selected_dataset["candidate_number"] = np.arange(
    1, len(selected_dataset) + 1
)

# Dataset splitting is performed separately.
if "split" in selected_dataset.columns:

    selected_dataset = selected_dataset.drop(
        columns=["split"]
    )

assert len(selected_dataset) == TARGET_SAMPLES
assert selected_dataset["sample_id"].is_unique

excluded_dataset = dataset.loc[
    ~dataset["sample_id"].isin(
        selected_dataset["sample_id"]
    )
].copy()

assert (
    len(selected_dataset) + len(excluded_dataset)
    == len(dataset)
)


bins = [
    0.0,
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    np.inf
]

labels = [
    "0-1%",
    "1-5%",
    "5-10%",
    "10-25%",
    "25-50%",
    "50-75%",
    "75-100%"
]


def calculate_distribution(df):

    categories = pd.cut(
        df["burned_ratio"],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    )

    return categories.value_counts(
        sort=False
    ).reindex(
        labels,
        fill_value=0
    )


original_distribution = calculate_distribution(dataset)

selected_distribution = calculate_distribution(
    selected_dataset
)

excluded_distribution = calculate_distribution(
    excluded_dataset
)

distribution_df = pd.DataFrame({
    "burned_area_group": labels,
    "original_samples": original_distribution.values,
    "selected_samples": selected_distribution.values,
    "excluded_samples": excluded_distribution.values
})

print("\nBurned Area Distribution\n")

print(distribution_df.to_string(index=False))

print("\nSelected Dataset Summary\n")

print("Selected samples:", len(selected_dataset))
print("Excluded samples:", len(excluded_dataset))
print("Selected unique UUIDs:", selected_dataset["uuid"].nunique())

print(
    "Mean burned ratio:",
    f"{selected_dataset['burned_ratio'].mean() * 100:.2f}%"
)

print(
    "Median burned ratio:",
    f"{selected_dataset['burned_ratio'].median() * 100:.2f}%"
)

print(
    "Completely unburned samples:",
    selected_dataset["burned_ratio"].eq(0).sum()
)

print(
    "Samples below 1% burned:",
    selected_dataset["burned_ratio"].lt(0.01).sum()
)

print(
    "Samples above or equal to 1% burned:",
    selected_dataset["burned_ratio"].ge(0.01).sum()
)

uuid_distribution = (
    selected_dataset.groupby("uuid")
    .size()
    .sort_values(ascending=False)
)

print("\nTop 10 UUIDs by Sample Count\n")

print(uuid_distribution.head(10).to_string())

print("\nMaximum samples per UUID:", uuid_distribution.max())


# Save candidate selection and distribution statistics.
selected_dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

excluded_dataset.to_csv(
    RESULTS_DIR / "excluded_candidates.csv",
    index=False
)

distribution_df.to_csv(
    RESULTS_DIR / "burned_area_distribution.csv",
    index=False
)

uuid_distribution.rename("sample_count").to_csv(
    RESULTS_DIR / "uuid_distribution.csv"
)


fig, axes = plt.subplots(1, 2, figsize=(15, 6))

positions = np.arange(len(labels))
width = 0.35

axes[0].bar(
    positions - width / 2,
    original_distribution.values,
    width,
    label="Original Valid Dataset"
)

axes[0].bar(
    positions + width / 2,
    selected_distribution.values,
    width,
    label="Selected Dataset"
)

axes[0].set_xticks(positions, labels)
axes[0].set_title("Burned Area Distribution")
axes[0].set_xlabel("Burned Area Ratio")
axes[0].set_ylabel("Number of Samples")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

axes[1].hist(
    selected_dataset["burned_ratio"] * 100,
    bins=30,
    edgecolor="black",
    alpha=0.8
)

axes[1].set_title("Selected Dataset Burned Ratios")
axes[1].set_xlabel("Burned Area (%)")
axes[1].set_ylabel("Number of Samples")
axes[1].grid(axis="y", alpha=0.3)

fig.suptitle(
    "Wildfire Dataset Preparation",
    fontsize=15
)

plt.tight_layout()

fig.savefig(
    RESULTS_DIR / "dataset_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("\nSaved dataset:", OUTPUT_PATH)
print("Saved results:", RESULTS_DIR)
print("\nDataset candidate selection completed.")
print("No dataset split has been assigned.")
print("No dNBR or AI performance filters applied.")