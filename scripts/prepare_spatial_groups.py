from pathlib import Path
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
import shapely

from shapely.geometry import box
from pyproj import CRS, Transformer


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_candidates.csv"
)

METADATA_PATH = (
    ROOT_DIR / "data" / "raw" / "metadata.parquet"
)

OUTPUT_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_grouped.csv"
)

FOOTPRINTS_PATH = (
    ROOT_DIR / "data" / "processed" / "dataset_footprints.csv"
)

RESULTS_DIR = ROOT_DIR / "results" / "dataset_preparation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:3310"
PIXEL_SIZE = 20
MIN_SPATIAL_DISTANCE = 1000
MIN_FOOTPRINT_IOU = 0.99


class UnionFind:

    def __init__(self, items):

        self.parent = {
            item: item
            for item in items
        }

    def find(self, item):

        if self.parent[item] != item:

            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, first, second):

        first_root = self.find(first)
        second_root = self.find(second)

        if first_root != second_root:
            self.parent[second_root] = first_root


@lru_cache(maxsize=None)
def get_transformer(source_crs):

    return Transformer.from_crs(
        source_crs,
        TARGET_CRS,
        always_xy=True
    )


def create_footprint(row):

    x = np.asarray(
        row["x"], dtype=np.float64
    ).ravel()

    y = np.asarray(
        row["y"], dtype=np.float64
    ).ravel()

    if len(x) != 512 or len(y) != 512:
        raise ValueError("Unexpected coordinate dimensions.")

    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
    ):

        raise ValueError("Invalid coordinates.")

    if not np.allclose(
        np.abs(np.diff(x)), PIXEL_SIZE
    ):

        raise ValueError("Unexpected X pixel spacing.")

    if not np.allclose(
        np.abs(np.diff(y)), PIXEL_SIZE
    ):

        raise ValueError("Unexpected Y pixel spacing.")

    half_pixel = PIXEL_SIZE / 2

    geometry = box(
        x.min() - half_pixel,
        y.min() - half_pixel,
        x.max() + half_pixel,
        y.max() + half_pixel
    )

    geometry = shapely.segmentize(
        geometry,
        max_segment_length=500
    )

    source_crs = CRS.from_user_input(
        row["crs"]
    ).to_string()

    transformer = get_transformer(source_crs)

    projected_geometry = shapely.transform(
        geometry,
        transformer.transform,
        interleaved=False
    )

    if (
        projected_geometry.is_empty
        or not projected_geometry.is_valid
    ):

        raise ValueError("Invalid projected geometry.")

    return projected_geometry


dataset = pd.read_csv(DATASET_PATH)
metadata = pd.read_parquet(METADATA_PATH)

assert dataset["sample_id"].is_unique

metadata["uuid"] = metadata["uuid"].astype(str)

metadata["patch"] = pd.to_numeric(
    metadata["patch"],
    errors="coerce"
)

print("Candidate samples:", len(dataset))
print("Candidate UUIDs:", dataset["uuid"].nunique())
print("Metadata rows:", len(metadata))
print("Target CRS:", TARGET_CRS)

print("\nCreating spatial footprints...\n")

footprint_records = []
excluded_records = []
geometry_lookup = {}


# Validate pre-fire and post-fire geographic coverage.
for index, sample in enumerate(
    dataset.itertuples(index=False),
    start=1
):

    sample_id = sample.sample_id

    uuid, patch = sample_id.rsplit("_", 1)

    patch = int(patch)

    matching = metadata.loc[
        (metadata["uuid"] == uuid)
        & (metadata["patch"] == patch)
    ]

    pre_rows = matching.loc[
        matching["post"] == False
    ]

    post_rows = matching.loc[
        matching["post"] == True
    ]

    try:

        if len(pre_rows) != 1 or len(post_rows) != 1:

            raise ValueError(
                f"Unexpected metadata rows: "
                f"pre={len(pre_rows)}, post={len(post_rows)}"
            )

        pre_geometry = create_footprint(pre_rows.iloc[0])

        post_geometry = create_footprint(post_rows.iloc[0])

        intersection_area = pre_geometry.intersection(
            post_geometry
        ).area

        union_geometry = pre_geometry.union(post_geometry)

        footprint_iou = intersection_area / union_geometry.area

        if footprint_iou < MIN_FOOTPRINT_IOU:

            raise ValueError(
                f"Pre/post footprint mismatch: "
                f"IoU={footprint_iou:.6f}"
            )

        geometry_lookup[sample_id] = union_geometry

        footprint_records.append({
            "sample_id": sample_id,
            "uuid": uuid,
            "patch": patch,
            "geometry_wkt": union_geometry.wkt,
            "crs": TARGET_CRS,
            "area_km2": union_geometry.area / 1e6,
            "pre_post_footprint_iou": footprint_iou
        })

        print(
            f"[{index:03d}/{len(dataset)}] "
            f"{sample_id} | "
            f"IoU={footprint_iou:.6f} | OK"
        )

    except ValueError as error:

        excluded_records.append({
            "sample_id": sample_id,
            "uuid": uuid,
            "reason": str(error)
        })

        print(
            f"[{index:03d}/{len(dataset)}] "
            f"{sample_id} | EXCLUDED | {error}"
        )


footprints = pd.DataFrame(footprint_records)

excluded = pd.DataFrame(
    excluded_records,
    columns=["sample_id", "uuid", "reason"]
)

dataset = dataset.loc[
    dataset["sample_id"].isin(geometry_lookup)
].copy()

if dataset.empty:
    raise RuntimeError("No valid spatial footprints.")

assert len(dataset) == len(footprints)
assert dataset["sample_id"].is_unique

print("\nFootprint Quality Summary")
print("Valid samples:", len(dataset))
print("Excluded samples:", len(excluded))

print(
    "Minimum pre/post footprint IoU:",
    footprints["pre_post_footprint_iou"].min()
)

sample_ids = sorted(
    dataset["sample_id"].tolist()
)

uuid_lookup = dataset.set_index(
    "sample_id"
)["uuid"].to_dict()

union_find = UnionFind(sample_ids)

print("\nBuilding spatial groups...\n")

uuid_connections = 0
spatial_connections = 0
overlap_connections = 0

connection_records = []


# Group overlapping, nearby, or related samples.
for first, second in combinations(sample_ids, 2):

    same_uuid = uuid_lookup[first] == uuid_lookup[second]

    first_geometry = geometry_lookup[first]
    second_geometry = geometry_lookup[second]

    distance = first_geometry.distance(second_geometry)

    overlap = first_geometry.intersects(second_geometry)

    nearby = distance < MIN_SPATIAL_DISTANCE

    if same_uuid:
        uuid_connections += 1

    if nearby:
        spatial_connections += 1

    if overlap:
        overlap_connections += 1

    if same_uuid or nearby or overlap:

        union_find.union(first, second)

        connection_records.append({
            "sample_id_1": first,
            "sample_id_2": second,
            "same_uuid": same_uuid,
            "footprint_overlap": overlap,
            "distance_m": distance
        })


root_to_group = {}
group_lookup = {}

for sample_id in sample_ids:

    root = union_find.find(sample_id)

    if root not in root_to_group:

        root_to_group[root] = (
            f"group_{len(root_to_group) + 1:03d}"
        )

    group_lookup[sample_id] = root_to_group[root]


dataset["spatial_group"] = dataset["sample_id"].map(
    group_lookup
)

footprints["spatial_group"] = footprints["sample_id"].map(
    group_lookup
)

assert dataset["spatial_group"].notna().all()

assert (
    dataset.groupby("uuid")["spatial_group"]
    .nunique().max() == 1
)

group_summary = (
    dataset.groupby("spatial_group")
    .agg(
        sample_count=("sample_id", "count"),
        uuid_count=("uuid", "nunique"),
        mean_burned_ratio=("burned_ratio", "mean"),
        min_burned_ratio=("burned_ratio", "min"),
        max_burned_ratio=("burned_ratio", "max")
    )
    .reset_index()
    .sort_values("sample_count", ascending=False)
)

print("\nSpatial Group Summary\n")

print("Total samples:", len(dataset))
print("Unique UUIDs:", dataset["uuid"].nunique())
print("Total spatial groups:", dataset["spatial_group"].nunique())
print("Same UUID connections:", uuid_connections)
print("Spatial connections within 1 km:", spatial_connections)
print("Footprint overlap connections:", overlap_connections)

print(
    "Maximum spatial group size:",
    group_summary["sample_count"].max()
)

print(
    "Single-sample groups:",
    group_summary["sample_count"].eq(1).sum()
)

print("\nTop 15 Spatial Groups by Sample Count\n")

print(group_summary.head(15).to_string(index=False))


# Verify spatial separation between groups.
print("\nVerifying spatial group separation...")

cross_group_uuid_count = 0
cross_group_overlap_count = 0
cross_group_nearby_count = 0

min_group_distance = np.inf

for first, second in combinations(sample_ids, 2):

    if group_lookup[first] == group_lookup[second]:
        continue

    if uuid_lookup[first] == uuid_lookup[second]:
        cross_group_uuid_count += 1

    first_geometry = geometry_lookup[first]
    second_geometry = geometry_lookup[second]

    distance = first_geometry.distance(second_geometry)

    min_group_distance = min(
        min_group_distance, distance
    )

    if first_geometry.intersects(second_geometry):
        cross_group_overlap_count += 1

    if distance < MIN_SPATIAL_DISTANCE:
        cross_group_nearby_count += 1

assert cross_group_uuid_count == 0
assert cross_group_overlap_count == 0
assert cross_group_nearby_count == 0

print("Cross-group UUID overlap:", cross_group_uuid_count)
print("Cross-group footprint overlap:", cross_group_overlap_count)
print("Cross-group pairs within 1 km:", cross_group_nearby_count)

print(
    "Minimum distance between groups:",
    f"{min_group_distance / 1000:.2f} km"
)

print("Spatial grouping verification: PASSED")


# Save geographic footprints and spatial group assignments.
dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

footprints.to_csv(
    FOOTPRINTS_PATH,
    index=False
)

excluded.to_csv(
    RESULTS_DIR / "spatially_invalid_samples.csv",
    index=False
)

group_summary.to_csv(
    RESULTS_DIR / "spatial_group_summary.csv",
    index=False
)

pd.DataFrame(connection_records).to_csv(
    RESULTS_DIR / "spatial_connections.csv",
    index=False
)

print("\nSaved grouped dataset:", OUTPUT_PATH)
print("Saved footprints:", FOOTPRINTS_PATH)
print("Saved grouping results:", RESULTS_DIR)

print("\nDataset spatial grouping completed.")
print("No train/validation/test split assigned.")
print("No manually forced training samples.")