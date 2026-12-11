from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

DEMO_DIR = ROOT_DIR / "data" / "demo"

CATALOG_PATH = DEMO_DIR / "catalog.json"

MODEL_PATH = ROOT_DIR / "models" / "wildfire_decoder.pt"

EXPECTED_IMAGE_SHAPE = (512, 512, 12)
EXPECTED_MASK_SHAPE = (512, 512)
EXPECTED_EMBEDDING_SHAPE = (1536, 32, 32)


def read_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


@lru_cache(maxsize=1)
def load_catalog():

    catalog = read_json(CATALOG_PATH)

    samples = catalog["samples"]

    assert catalog["sample_count"] == len(samples)

    demo_ids = [
        sample["demo_id"]
        for sample in samples
    ]

    assert len(demo_ids) == len(set(demo_ids))

    return catalog


def list_wildfires():

    catalog = load_catalog()

    return [
        {
            "demo_id": sample["demo_id"],
            "display_name": sample["display_name"],
            "center": sample["center"],
            "pre_fire_timestamp": sample["pre_fire_timestamp"],
            "post_fire_timestamp": sample["post_fire_timestamp"]
        }
        for sample in catalog["samples"]
    ]


def get_catalog_entry(demo_id):

    catalog = load_catalog()

    for sample in catalog["samples"]:

        if sample["demo_id"] == demo_id:

            return sample

    available_ids = [
        sample["demo_id"]
        for sample in catalog["samples"]
    ]

    raise ValueError(
        f"Unknown wildfire ID: {demo_id}. "
        f"Available IDs: {available_ids}"
    )


def get_sample_directory(demo_id):

    entry = get_catalog_entry(demo_id)

    return DEMO_DIR / entry["demo_id"]


@lru_cache(maxsize=5)
def load_metadata(demo_id):

    sample_dir = get_sample_directory(demo_id)

    metadata = read_json(
        sample_dir / "metadata.json"
    )

    assert metadata["demo_id"] == demo_id
    assert metadata["split"] == "test"

    return metadata


def get_wildfire_info(demo_id):

    metadata = load_metadata(demo_id)

    geography = metadata["post_fire_geography"]

    return {
        "demo_id": demo_id,
        "display_name": metadata["display_name"],
        "sample_id": metadata["sample_id"],
        "dataset": metadata["dataset"],
        "sensor": metadata["sensor"],
        "satellite_product_id": metadata["event_name"],
        "pre_fire_timestamp": metadata["pre_fire_timestamp"],
        "post_fire_timestamp": metadata["post_fire_timestamp"],
        "latitude": geography["center"]["latitude"],
        "longitude": geography["center"]["longitude"],
        "source_crs": geography["source_crs"],
        "geographic_crs": geography["geographic_crs"],
        "geographic_bounds": geography["geographic_bounds"],
        "pixel_size_m": geography["pixel_size_m"],
        "pixel_area_ha": geography["pixel_area_ha"],
        "image_width": geography["width"],
        "image_height": geography["height"]
    }


@lru_cache(maxsize=5)
def load_images(demo_id):

    sample_dir = get_sample_directory(demo_id)

    pre_fire = np.load(
        sample_dir / "pre_fire.npy",
        allow_pickle=False
    )

    post_fire = np.load(
        sample_dir / "post_fire.npy",
        allow_pickle=False
    )

    assert pre_fire.shape == EXPECTED_IMAGE_SHAPE
    assert post_fire.shape == EXPECTED_IMAGE_SHAPE

    pre_fire.setflags(write=False)
    post_fire.setflags(write=False)

    return pre_fire, post_fire


@lru_cache(maxsize=5)
def load_ground_truth(demo_id):

    sample_dir = get_sample_directory(demo_id)

    ground_truth = np.load(
        sample_dir / "ground_truth.npy",
        allow_pickle=False
    )

    assert ground_truth.shape == EXPECTED_MASK_SHAPE
    assert np.isin(ground_truth, [0, 1]).all()

    ground_truth.setflags(write=False)

    return ground_truth


@lru_cache(maxsize=5)
def load_embedding(demo_id):

    sample_dir = get_sample_directory(demo_id)

    metadata = load_metadata(demo_id)

    sample = torch.load(
        sample_dir / "embedding.pt",
        map_location="cpu",
        weights_only=True
    )

    assert sample["sample_id"] == metadata["sample_id"]
    assert sample["uuid"] == metadata["uuid"]
    assert sample["split"] == "test"

    features = sample["features"]

    assert tuple(
        features.shape
    ) == EXPECTED_EMBEDDING_SHAPE

    assert features.dtype == torch.float32

    assert torch.isfinite(
        features
    ).all().item()

    return features.contiguous()


def main():

    print("Wildfire Data Loader Test")
    print("Demo directory:", DEMO_DIR)

    assert MODEL_PATH.exists(), (
        f"Model not found: {MODEL_PATH}"
    )

    wildfires = list_wildfires()

    print("Available wildfires:", len(wildfires))

    for wildfire in wildfires:

        demo_id = wildfire["demo_id"]

        print(f"\nChecking {demo_id}")

        info = get_wildfire_info(demo_id)

        pre_fire, post_fire = load_images(demo_id)

        ground_truth = load_ground_truth(demo_id)

        embedding = load_embedding(demo_id)

        print("Display name:", info["display_name"])

        print("Latitude:", info["latitude"])
        print("Longitude:", info["longitude"])

        print("Pre-fire timestamp:", info["pre_fire_timestamp"])
        print("Post-fire timestamp:", info["post_fire_timestamp"])

        print("Source CRS:", info["source_crs"])

        print("Pre-fire shape:", pre_fire.shape)
        print("Post-fire shape:", post_fire.shape)
        print("Ground truth shape:", ground_truth.shape)
        print("Embedding shape:", tuple(embedding.shape))

        print("Status: PASSED")

    print("\nModel file:", MODEL_PATH)

    print("\nAll demo samples successfully loaded.")
    print("Data loader verification: PASSED")


if __name__ == "__main__":
    main()
