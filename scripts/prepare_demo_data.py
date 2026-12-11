from pathlib import Path
import json
import shutil

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import torch

from pyproj import CRS, Transformer


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "training_dataset.csv"
)

HDF5_PATH = ROOT_DIR / "data" / "raw" / "512x512.hdf5"

METADATA_PATH = (
    ROOT_DIR / "data" / "raw" / "metadata.parquet"
)

EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings" / "test"

OUTPUT_DIR = ROOT_DIR / "data" / "demo"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PIXEL_SIZE = 20

EXPECTED_IMAGE_SHAPE = (512, 512, 12)
EXPECTED_MASK_SHAPE = (512, 512)
EXPECTED_EMBEDDING_SHAPE = (1536, 32, 32)

BAND_NAMES = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12"
]


def save_json(payload, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def get_metadata_rows(metadata, sample_id):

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

    if len(pre_rows) != 1 or len(post_rows) != 1:

        raise ValueError(
            f"Unexpected metadata rows for {sample_id}: "
            f"pre={len(pre_rows)}, post={len(post_rows)}"
        )

    return pre_rows.iloc[0], post_rows.iloc[0]


def create_geographic_metadata(row):

    x = np.asarray(
        row["x"],
        dtype=np.float64
    ).ravel()

    y = np.asarray(
        row["y"],
        dtype=np.float64
    ).ravel()

    assert len(x) == 512
    assert len(y) == 512

    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    assert np.allclose(
        np.abs(np.diff(x)),
        PIXEL_SIZE
    )

    assert np.allclose(
        np.abs(np.diff(y)),
        PIXEL_SIZE
    )

    source_crs = CRS.from_user_input(
        row["crs"]
    ).to_string()

    half_pixel = PIXEL_SIZE / 2

    xmin = float(x.min() - half_pixel)
    ymin = float(y.min() - half_pixel)
    xmax = float(x.max() + half_pixel)
    ymax = float(y.max() + half_pixel)

    transformer = Transformer.from_crs(
        source_crs,
        "EPSG:4326",
        always_xy=True
    )

    west, south, east, north = (
        transformer.transform_bounds(
            xmin,
            ymin,
            xmax,
            ymax,
            densify_pts=21
        )
    )

    center_x = (xmin + xmax) / 2
    center_y = (ymin + ymax) / 2

    longitude, latitude = transformer.transform(
        center_x,
        center_y
    )

    corners = {}

    projected_corners = {
        "upper_left": (xmin, ymax),
        "upper_right": (xmax, ymax),
        "lower_right": (xmax, ymin),
        "lower_left": (xmin, ymin)
    }

    for name, coordinates in projected_corners.items():

        lon, lat = transformer.transform(
            *coordinates
        )

        corners[name] = [
            float(lon),
            float(lat)
        ]

    return {
        "source_crs": source_crs,
        "geographic_crs": "EPSG:4326",
        "pixel_size_m": PIXEL_SIZE,
        "pixel_area_ha": (
            PIXEL_SIZE ** 2 / 10000
        ),
        "width": len(x),
        "height": len(y),
        "x_coordinates": x.tolist(),
        "y_coordinates": y.tolist(),
        "projected_bounds": {
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax
        },
        "geographic_bounds": {
            "west": float(west),
            "south": float(south),
            "east": float(east),
            "north": float(north)
        },
        "center": {
            "latitude": float(latitude),
            "longitude": float(longitude)
        },
        "geographic_corners": corners
    }


def get_timestamp(row):

    timestamp = row.get("timestamp")

    if timestamp is None or pd.isna(timestamp):

        return None

    return str(timestamp)


def get_event_name(row, default_name):

    name = row.get("name")

    if name is None or pd.isna(name):

        return default_name

    name = str(name).strip()

    return name if name else default_name


def load_raw_sample(hdf, sample_id):

    group = hdf[sample_id]

    pre_fire = group["pre_fire"][:]
    post_fire = group["post_fire"][:]

    ground_truth = (
        group["mask"][:]
        .squeeze()
        .astype(np.uint8)
    )

    assert pre_fire.shape == EXPECTED_IMAGE_SHAPE
    assert post_fire.shape == EXPECTED_IMAGE_SHAPE
    assert ground_truth.shape == EXPECTED_MASK_SHAPE

    assert np.isin(
        group["mask"][:],
        [0, 1]
    ).all()

    return pre_fire, post_fire, ground_truth


def validate_embedding(
    embedding_path,
    sample_id,
    uuid,
    ground_truth
):

    sample = torch.load(
        embedding_path,
        map_location="cpu",
        weights_only=True
    )

    assert sample["sample_id"] == sample_id
    assert sample["uuid"] == uuid
    assert sample["split"] == "test"

    features = sample["features"]
    mask = sample["mask"]

    assert tuple(
        features.shape
    ) == EXPECTED_EMBEDDING_SHAPE

    assert tuple(
        mask.shape
    ) == EXPECTED_MASK_SHAPE

    assert features.dtype == torch.float32

    assert torch.isfinite(
        features
    ).all().item()

    assert np.array_equal(
        mask.cpu().numpy(),
        ground_truth
    )


def main():

    dataset = pd.read_csv(DATASET_PATH)

    test_dataset = (
        dataset.loc[dataset["split"] == "test"]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    assert not test_dataset.empty
    assert test_dataset["sample_id"].is_unique

    metadata = pd.read_parquet(METADATA_PATH)

    metadata["uuid"] = metadata["uuid"].astype(str)

    metadata["patch"] = pd.to_numeric(
        metadata["patch"],
        errors="coerce"
    )

    print("Preparing wildfire demo dataset...")
    print("Test samples:", len(test_dataset))

    catalog = []

    with h5py.File(HDF5_PATH, "r") as hdf:

        for index, row in enumerate(
            test_dataset.itertuples(index=False),
            start=1
        ):

            demo_id = f"wildfire_{index:02d}"

            display_name = f"Wildfire {index}"

            sample_id = row.sample_id

            sample_dir = OUTPUT_DIR / demo_id

            sample_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            print(f"\nPreparing {display_name}")

            pre_fire, post_fire, ground_truth = (
                load_raw_sample(hdf, sample_id)
            )

            pre_metadata, post_metadata = (
                get_metadata_rows(
                    metadata,
                    sample_id
                )
            )

            pre_geo = create_geographic_metadata(
                pre_metadata
            )

            post_geo = create_geographic_metadata(
                post_metadata
            )

            embedding_path = (
                EMBEDDINGS_DIR / f"{sample_id}.pt"
            )

            if not embedding_path.exists():

                raise FileNotFoundError(
                    f"Missing embedding: {embedding_path}"
                )

            validate_embedding(
                embedding_path,
                sample_id,
                row.uuid,
                ground_truth
            )

            reference_burned_ratio = float(
                ground_truth.mean()
            )

            assert np.isclose(
                reference_burned_ratio,
                row.burned_ratio,
                atol=1e-6,
                rtol=0
            )

            event_name = get_event_name(
                post_metadata,
                display_name
            )

            pre_timestamp = get_timestamp(
                pre_metadata
            )

            post_timestamp = get_timestamp(
                post_metadata
            )

            np.save(
                sample_dir / "pre_fire.npy",
                pre_fire,
                allow_pickle=False
            )

            np.save(
                sample_dir / "post_fire.npy",
                post_fire,
                allow_pickle=False
            )

            np.save(
                sample_dir / "ground_truth.npy",
                ground_truth,
                allow_pickle=False
            )

            shutil.copy2(
                embedding_path,
                sample_dir / "embedding.pt"
            )

            sample_metadata = {
                "demo_id": demo_id,
                "display_name": display_name,
                "event_name": event_name,
                "sample_id": sample_id,
                "uuid": row.uuid,
                "spatial_group": row.spatial_group,
                "split": "test",
                "dataset": "CaBuAr",
                "sensor": "Sentinel-2",
                "image_shape": list(EXPECTED_IMAGE_SHAPE),
                "band_names": BAND_NAMES,
                "embedding_shape": list(
                    EXPECTED_EMBEDDING_SHAPE
                ),
                "pre_fire_timestamp": pre_timestamp,
                "post_fire_timestamp": post_timestamp,
                "pre_fire_geography": pre_geo,
                "post_fire_geography": post_geo,
                "files": {
                    "pre_fire": "pre_fire.npy",
                    "post_fire": "post_fire.npy",
                    "ground_truth": "ground_truth.npy",
                    "embedding": "embedding.pt"
                }
            }

            save_json(
                sample_metadata,
                sample_dir / "metadata.json"
            )

            catalog.append({
                "demo_id": demo_id,
                "display_name": display_name,
                "event_name": event_name,
                "sample_id": sample_id,
                "spatial_group": row.spatial_group,
                "pre_fire_timestamp": pre_timestamp,
                "post_fire_timestamp": post_timestamp,
                "center": post_geo["center"],
                "geographic_bounds": (
                    post_geo["geographic_bounds"]
                ),
                "metadata_path": (
                    f"{demo_id}/metadata.json"
                )
            })

            sample_size = sum(
                path.stat().st_size
                for path in sample_dir.iterdir()
                if path.is_file()
            ) / (1024 ** 2)

            print("Demo ID:", demo_id)

            print("Display name:", display_name)

            print("Event name:", event_name)

            print("Sample ID:", sample_id)

            print("Spatial group:", row.spatial_group)

            print("Pre-fire timestamp:", pre_timestamp)

            print("Post-fire timestamp:", post_timestamp)

            print(
                "Center:",
                post_geo["center"]
            )

            print(
                "Image shape:",
                pre_fire.shape
            )

            print(
                "Embedding shape:",
                EXPECTED_EMBEDDING_SHAPE
            )

            print(
                "Reference burned ratio:",
                f"{reference_burned_ratio * 100:.2f}%"
            )

            print(
                "Storage:",
                f"{sample_size:.2f} MiB"
            )

            print("Status: PASSED")

    catalog_payload = {
        "dataset": "CaBuAr",
        "sensor": "Sentinel-2",
        "sample_count": len(catalog),
        "samples": catalog
    }

    save_json(
        catalog_payload,
        OUTPUT_DIR / "catalog.json"
    )

    total_size = sum(
        path.stat().st_size
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
    ) / (1024 ** 2)

    print("\nDemo Dataset Summary")

    print("Total demo samples:", len(catalog))

    print(
        "Total storage:",
        f"{total_size:.2f} MiB"
    )

    print(
        "Catalog:",
        OUTPUT_DIR / "catalog.json"
    )

    print("Output directory:", OUTPUT_DIR)

    print("\nAll demo samples successfully prepared.")

    print("No AI predictions precomputed.")
    print("No dNBR or NDVI results precomputed.")
    print("No model retraining performed.")


if __name__ == "__main__":
    main()
