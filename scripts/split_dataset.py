from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from shapely import wkt


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_grouped.csv"
)

FOOTPRINTS_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_footprints.csv"
)

OUTPUT_PATH = (
    ROOT_DIR / "data" / "processed" / "training_dataset.csv"
)

RESULTS_DIR = ROOT_DIR / "results" / "dataset_preparation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TEST_SAMPLES = 5

TEST_MIN_BURNED_RATIO = 0.10
TEST_MAX_BURNED_RATIO = 0.70

VALIDATION_MIN_SAMPLES = 5
VALIDATION_MAX_SAMPLES = 10

MIN_VALIDATION_GROUPS = 3

MIN_VALIDATION_HIGH_BURN_SAMPLES = 2
VALIDATION_HIGH_BURN_THRESHOLD = 0.10

MIN_SPATIAL_DISTANCE = 1000

rng = np.random.default_rng(RANDOM_STATE)


dataset = pd.read_csv(DATASET_PATH)
footprints = pd.read_csv(FOOTPRINTS_PATH)

dataset = (
    dataset.sort_values("sample_id")
    .reset_index(drop=True)
)

assert len(dataset) == 197
assert dataset["sample_id"].is_unique
assert dataset["spatial_group"].nunique() == 37
assert footprints["sample_id"].is_unique

geometry_lookup = {
    row.sample_id: wkt.loads(row.geometry_wkt)
    for row in footprints.itertuples(index=False)
}

assert set(dataset["sample_id"]).issubset(geometry_lookup)

print("Total samples:", len(dataset))
print("Spatial groups:", dataset["spatial_group"].nunique())
print("Random seed:", RANDOM_STATE)


# Select test candidates by burned area coverage.
test_candidates = dataset.loc[
    dataset["burned_ratio"].between(
        TEST_MIN_BURNED_RATIO,
        TEST_MAX_BURNED_RATIO
    )
].copy()

eligible_test_groups = sorted(
    test_candidates["spatial_group"].unique()
)

print("\nTest Candidate Summary")

print("Eligible test samples:", len(test_candidates))
print("Eligible test spatial groups:", len(eligible_test_groups))

if len(eligible_test_groups) < TEST_SAMPLES:
    raise RuntimeError("Not enough eligible test spatial groups.")

selected_test_groups = sorted(
    rng.choice(
        eligible_test_groups,
        size=TEST_SAMPLES,
        replace=False
    ).tolist()
)

selected_test_ids = []


# Randomly select one test sample from each selected group.
for group in selected_test_groups:

    group_candidates = (
        test_candidates.loc[
            test_candidates["spatial_group"] == group
        ]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    selected_index = rng.integers(len(group_candidates))

    selected_test_ids.append(
        group_candidates.iloc[selected_index]["sample_id"]
    )


# Protect the existing test assignment.
previous_split = None

if OUTPUT_PATH.exists():

    previous_split = pd.read_csv(OUTPUT_PATH)

    previous_test_ids = set(
        previous_split.loc[
            previous_split["split"] == "test",
            "sample_id"
        ]
    )

    assert set(selected_test_ids) == previous_test_ids, (
        "Test selection differs from the existing split."
    )

    print("\nExisting test set verified: UNCHANGED")


dataset["split"] = "train"
dataset["exclusion_reason"] = ""


# Keep related test samples out of training and validation.
test_group_mask = dataset["spatial_group"].isin(
    selected_test_groups
)

dataset.loc[test_group_mask, "split"] = "excluded"

dataset.loc[
    test_group_mask,
    "exclusion_reason"
] = "same_spatial_group_as_test"

selected_test_mask = dataset["sample_id"].isin(
    selected_test_ids
)

dataset.loc[selected_test_mask, "split"] = "test"

dataset.loc[selected_test_mask, "exclusion_reason"] = ""


# Prepare validation candidates from the remaining groups.
remaining_dataset = dataset.loc[
    dataset["split"] == "train"
].copy()

remaining_dataset["high_burn"] = (
    remaining_dataset["burned_ratio"]
    >= VALIDATION_HIGH_BURN_THRESHOLD
)

group_summary = (
    remaining_dataset.groupby("spatial_group")
    .agg(
        sample_count=("sample_id", "count"),
        high_burn_count=("high_burn", "sum")
    )
)

eligible_validation_groups = sorted(
    group_summary.loc[
        group_summary["sample_count"] <= VALIDATION_MAX_SAMPLES
    ].index.tolist()
)

group_sizes = group_summary["sample_count"].to_dict()

group_high_burn_counts = (
    group_summary["high_burn_count"].to_dict()
)

print("\nValidation Candidate Summary")

print("Available samples:", len(remaining_dataset))

print(
    "Available spatial groups:",
    remaining_dataset["spatial_group"].nunique()
)

print(
    "Available samples with burned ratio >= 10%:",
    remaining_dataset["high_burn"].sum()
)

print(
    "Eligible validation groups:",
    len(eligible_validation_groups)
)


# Find the smallest validation set satisfying all constraints.
selected_validation_groups = None
selected_validation_size = None

for target_size in range(
    VALIDATION_MIN_SAMPLES,
    VALIDATION_MAX_SAMPLES + 1
):

    valid_combinations = []

    candidates = [
        group
        for group in eligible_validation_groups
        if group_sizes[group] <= target_size
    ]

    def search_combinations(
        start_index,
        selected_groups,
        sample_count,
        high_burn_count
    ):

        if sample_count == target_size:

            if (
                len(selected_groups) >= MIN_VALIDATION_GROUPS
                and high_burn_count >= MIN_VALIDATION_HIGH_BURN_SAMPLES
            ):

                valid_combinations.append(
                    tuple(selected_groups)
                )

            return

        for index in range(
            start_index, len(candidates)
        ):

            group = candidates[index]

            new_sample_count = (
                sample_count + group_sizes[group]
            )

            if new_sample_count > target_size:
                continue

            search_combinations(
                index + 1,
                selected_groups + [group],
                new_sample_count,
                high_burn_count + group_high_burn_counts[group]
            )

    search_combinations(
        start_index=0,
        selected_groups=[],
        sample_count=0,
        high_burn_count=0
    )

    print(
        f"Validation size {target_size}: "
        f"{len(valid_combinations)} valid combinations"
    )

    if valid_combinations:

        selected_index = rng.integers(
            len(valid_combinations)
        )

        selected_validation_groups = list(
            valid_combinations[selected_index]
        )

        selected_validation_size = target_size

        break

if selected_validation_groups is None:

    raise RuntimeError(
        "No valid validation combination found "
        "between 5 and 10 samples. "
        "Existing dataset files have not been modified."
    )

print("\nSelected validation size:", selected_validation_size)

print(
    "Selected validation groups:",
    selected_validation_groups
)

dataset.loc[
    dataset["spatial_group"].isin(selected_validation_groups),
    "split"
] = "validation"


# Separate active samples from excluded samples.
active_dataset = dataset.loc[
    dataset["split"] != "excluded"
].copy()

excluded_dataset = dataset.loc[
    dataset["split"] == "excluded"
].copy()

train_dataset = active_dataset.loc[
    active_dataset["split"] == "train"
].copy()

validation_dataset = active_dataset.loc[
    active_dataset["split"] == "validation"
].copy()

test_dataset = active_dataset.loc[
    active_dataset["split"] == "test"
].copy()


# Verify sample counts and group separation.
assert len(test_dataset) == TEST_SAMPLES

assert (
    VALIDATION_MIN_SAMPLES
    <= len(validation_dataset)
    <= VALIDATION_MAX_SAMPLES
)

assert len(train_dataset) > 0

assert test_dataset["spatial_group"].nunique() == TEST_SAMPLES

assert (
    validation_dataset["spatial_group"].nunique()
    >= MIN_VALIDATION_GROUPS
)

assert test_dataset["burned_ratio"].between(
    TEST_MIN_BURNED_RATIO,
    TEST_MAX_BURNED_RATIO
).all()

assert (
    validation_dataset["burned_ratio"]
    >= VALIDATION_HIGH_BURN_THRESHOLD
).sum() >= MIN_VALIDATION_HIGH_BURN_SAMPLES

assert (
    active_dataset.groupby("uuid")["split"]
    .nunique().max() == 1
)

assert (
    active_dataset.groupby("spatial_group")["split"]
    .nunique().max() == 1
)

assert (
    len(active_dataset) + len(excluded_dataset)
    == len(dataset)
)


# Protect the dataset used by the trained model.
if previous_split is not None:

    previous_assignment = (
        previous_split.set_index("sample_id")["split"]
        .sort_index()
    )

    current_assignment = (
        active_dataset.set_index("sample_id")["split"]
        .sort_index()
    )

    if not previous_assignment.equals(current_assignment):

        raise RuntimeError(
            "Dataset assignment differs from the existing split. "
            "Existing files have not been modified."
        )

    print("\nComplete dataset assignment verified: UNCHANGED")


summary_records = []

for split in ["train", "validation", "test", "excluded"]:

    subset = dataset.loc[dataset["split"] == split]

    summary_records.append({
        "split": split,
        "samples": len(subset),
        "uuids": subset["uuid"].nunique(),
        "spatial_groups": subset["spatial_group"].nunique(),
        "mean_burned_ratio": subset["burned_ratio"].mean(),
        "min_burned_ratio": subset["burned_ratio"].min(),
        "max_burned_ratio": subset["burned_ratio"].max()
    })

summary_df = pd.DataFrame(summary_records)

print("\nDataset Split Summary\n")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

for split, subset in [
    ("Validation", validation_dataset),
    ("Test", test_dataset)
]:

    display_df = subset[[
        "sample_id",
        "spatial_group",
        "burned_ratio"
    ]].copy()

    display_df["burned_percentage"] = (
        display_df["burned_ratio"] * 100
    )

    display_df = display_df.drop(columns=["burned_ratio"])

    print(f"\nSelected {split} Samples\n")

    print(
        display_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

print("\nValidation Quality Summary")

print(
    "Validation samples with burned ratio >= 10%:",
    (
        validation_dataset["burned_ratio"]
        >= VALIDATION_HIGH_BURN_THRESHOLD
    ).sum()
)

print(
    "Mean validation burned percentage:",
    f"{validation_dataset['burned_ratio'].mean() * 100:.2f}%"
)


# Verify spatial separation between active dataset splits.
split_datasets = {
    "train": train_dataset,
    "validation": validation_dataset,
    "test": test_dataset
}

verification_records = []

print("\nSpatial Leakage Verification\n")

for first_split, second_split in combinations(
    split_datasets.keys(), 2
):

    first_dataset = split_datasets[first_split]
    second_dataset = split_datasets[second_split]

    min_distance = np.inf
    overlap_count = 0
    nearby_count = 0

    shared_uuids = (
        set(first_dataset["uuid"])
        & set(second_dataset["uuid"])
    )

    shared_groups = (
        set(first_dataset["spatial_group"])
        & set(second_dataset["spatial_group"])
    )

    for first_id in first_dataset["sample_id"]:

        first_geometry = geometry_lookup[first_id]

        for second_id in second_dataset["sample_id"]:

            second_geometry = geometry_lookup[second_id]

            distance = first_geometry.distance(second_geometry)

            min_distance = min(min_distance, distance)

            if first_geometry.intersects(second_geometry):
                overlap_count += 1

            if distance < MIN_SPATIAL_DISTANCE:
                nearby_count += 1

    assert len(shared_uuids) == 0
    assert len(shared_groups) == 0
    assert overlap_count == 0
    assert nearby_count == 0

    verification_records.append({
        "first_split": first_split,
        "second_split": second_split,
        "shared_uuids": len(shared_uuids),
        "shared_groups": len(shared_groups),
        "overlapping_pairs": overlap_count,
        "pairs_within_1km": nearby_count,
        "min_distance_km": min_distance / 1000
    })

    print(f"{first_split} vs {second_split}")
    print("Shared UUIDs:", len(shared_uuids))
    print("Shared groups:", len(shared_groups))
    print("Overlapping pairs:", overlap_count)
    print("Pairs within 1 km:", nearby_count)
    print("Minimum distance:", f"{min_distance / 1000:.2f} km")
    print("Status: PASSED\n")


# Save dataset assignments and verification reports.
active_dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

dataset.to_csv(
    RESULTS_DIR / "full_split_assignment.csv",
    index=False
)

excluded_dataset.to_csv(
    RESULTS_DIR / "excluded_test_group_samples.csv",
    index=False
)

validation_dataset.to_csv(
    RESULTS_DIR / "selected_validation_samples.csv",
    index=False
)

test_dataset.to_csv(
    RESULTS_DIR / "selected_test_samples.csv",
    index=False
)

test_candidates.to_csv(
    RESULTS_DIR / "eligible_test_candidates.csv",
    index=False
)

summary_df.to_csv(
    RESULTS_DIR / "split_summary.csv",
    index=False
)

pd.DataFrame(verification_records).to_csv(
    RESULTS_DIR / "spatial_leakage_verification.csv",
    index=False
)

print("\nFinal Dataset Summary")

print("Training:", len(train_dataset))
print("Validation:", len(validation_dataset))
print("Test:", len(test_dataset))
print("Excluded:", len(excluded_dataset))
print("Active samples:", len(active_dataset))

print("\nSaved dataset:", OUTPUT_PATH)
print("Saved results:", RESULTS_DIR)

print("\nRandom spatial splitting completed.")
print("No manually selected samples.")
print("No dNBR performance filtering.")
print("No AI performance filtering.")