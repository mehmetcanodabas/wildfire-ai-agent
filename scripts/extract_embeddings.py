from pathlib import Path
import time
import gc

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "data" / "processed" / "training_dataset.csv"
HDF5_PATH = ROOT_DIR / "data" / "raw" / "512x512.hdf5"
OUTPUT_DIR = ROOT_DIR / "data" / "embeddings"
RESULTS_DIR = ROOT_DIR / "results" / "embedding_extraction"

SPLITS = ["train", "validation", "test"]

EXPECTED_COUNTS = {
    "train": 142,
    "validation": 6,
    "test": 5
}

EXPECTED_FEATURE_SHAPE = (1536, 32, 32)
EXPECTED_MASK_SHAPE = (512, 512)

DEVICE = torch.device("cpu")
NUM_THREADS = 2

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)


MEAN = torch.tensor(
    [
        1390.458,
        1503.317,
        1718.197,
        1853.910,
        2199.100,
        2779.975,
        2987.011,
        3083.234,
        3132.220,
        3162.988,
        2424.884,
        1857.648
    ],
    dtype=torch.float32
).view(1, 12, 1, 1)


STD = torch.tensor(
    [
        2106.761,
        2141.107,
        2038.973,
        2134.138,
        2085.321,
        1889.926,
        1820.257,
        1871.918,
        1753.829,
        1797.379,
        1434.261,
        1334.311
    ],
    dtype=torch.float32
).view(1, 12, 1, 1)


for split in SPLITS:

    (OUTPUT_DIR / split).mkdir(
        parents=True,
        exist_ok=True
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_backbone():

    from terratorch.registry import BACKBONE_REGISTRY

    print("\nLoading TerraMind backbone...")

    model = BACKBONE_REGISTRY.build(
        "terramind_v1_base",
        pretrained=True,
        modalities=["S2L2A"]
    )

    model = model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total backbone parameters:", f"{total_parameters:,}")
    print("Trainable backbone parameters:", trainable_parameters)

    return model


def preprocess_image(image):

    if image.shape != (512, 512, 12):

        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    tensor = torch.from_numpy(
        image.astype(np.float32)
    )

    tensor = (
        tensor.permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
    )

    tensor = (tensor - MEAN) / STD

    return tensor.to(DEVICE)


def extract_single_embedding(model, image):

    tensor = preprocess_image(image)

    with torch.inference_mode():

        outputs = model({
            "S2L2A": tensor
        })

        tokens = outputs[-1]

        if tokens.shape != (1, 1024, 768):

            raise ValueError(
                f"Unexpected token shape: {tokens.shape}"
            )

        features = (
            tokens.squeeze(0)
            .reshape(32, 32, 768)
            .permute(2, 0, 1)
            .contiguous()
            .cpu()
            .float()
        )

    if not torch.isfinite(features).all().item():
        raise ValueError("Non-finite embedding values.")

    return features


def extract_combined_embedding(
    model,
    pre_fire,
    post_fire
):

    pre_features = extract_single_embedding(
        model, pre_fire
    )

    post_features = extract_single_embedding(
        model, post_fire
    )

    combined_features = torch.cat(
        [pre_features, post_features],
        dim=0
    ).contiguous()

    assert tuple(
        combined_features.shape
    ) == EXPECTED_FEATURE_SHAPE

    return combined_features


def load_valid_embedding(
    path,
    sample_id,
    uuid,
    split,
    target_mask
):

    try:

        sample = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if sample["sample_id"] != sample_id:
            return None

        if sample["uuid"] != uuid:
            return None

        if sample["split"] != split:
            return None

        features = sample["features"]
        mask = sample["mask"]

        if tuple(features.shape) != EXPECTED_FEATURE_SHAPE:
            return None

        if tuple(mask.shape) != EXPECTED_MASK_SHAPE:
            return None

        if features.dtype != torch.float32:
            return None

        if not torch.isfinite(features).all().item():
            return None

        if not torch.equal(mask, target_mask):
            return None

        return features.cpu().contiguous()

    except Exception as error:

        print(f"Invalid embedding file: {path.name}")
        print(f"Reason: {error}")

        return None


def save_embedding(
    output_path,
    sample_id,
    uuid,
    split,
    features,
    mask
):

    payload = {
        "sample_id": sample_id,
        "uuid": uuid,
        "split": split,
        "features": features.float().cpu().contiguous(),
        "mask": mask.to(torch.uint8).cpu().contiguous()
    }

    temporary_path = output_path.with_suffix(".pt.tmp")

    torch.save(payload, temporary_path)

    temporary_path.replace(output_path)


def main():

    start_time = time.time()

    dataset = pd.read_csv(DATASET_PATH)

    assert len(dataset) == 153
    assert dataset["sample_id"].is_unique

    for split, expected_count in EXPECTED_COUNTS.items():

        actual_count = dataset["split"].eq(split).sum()

        assert actual_count == expected_count

    assert dataset.groupby("uuid")["split"].nunique().max() == 1

    assert (
        dataset.groupby("spatial_group")["split"]
        .nunique().max() == 1
    )

    dataset = (
        dataset.sort_values(["split", "sample_id"])
        .reset_index(drop=True)
    )

    print("Device:", DEVICE)
    print("PyTorch version:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())
    print("Total active samples:", len(dataset))

    for split, count in EXPECTED_COUNTS.items():
        print(f"{split.capitalize()} samples:", count)

    model = None

    records = []

    existing_count = 0
    extracted_count = 0

    print("\nPreparing embeddings...\n")

    with h5py.File(HDF5_PATH, "r") as hdf:

        for index, row in enumerate(
            dataset.itertuples(index=False),
            start=1
        ):

            sample_start = time.time()

            sample_id = row.sample_id
            uuid = row.uuid
            split = row.split

            output_path = (
                OUTPUT_DIR / split / f"{sample_id}.pt"
            )

            group = hdf[sample_id]

            mask_array = group["mask"][:].squeeze()

            if mask_array.shape != EXPECTED_MASK_SHAPE:

                raise ValueError(
                    f"Invalid mask shape: {sample_id}"
                )

            if not np.isin(mask_array, [0, 1]).all():

                raise ValueError(
                    f"Non-binary mask: {sample_id}"
                )

            target_mask = torch.from_numpy(
                mask_array.astype(np.uint8)
            )

            features = None

            # Validate an existing embedding before reuse.
            if output_path.exists():

                features = load_valid_embedding(
                    path=output_path,
                    sample_id=sample_id,
                    uuid=uuid,
                    split=split,
                    target_mask=target_mask
                )

            if features is not None:

                status = "existing"

                existing_count += 1

            else:

                # Extract only missing or invalid embeddings.
                if model is None:
                    model = load_backbone()

                pre_fire = group["pre_fire"][:]
                post_fire = group["post_fire"][:]

                features = extract_combined_embedding(
                    model=model,
                    pre_fire=pre_fire,
                    post_fire=post_fire
                )

                save_embedding(
                    output_path=output_path,
                    sample_id=sample_id,
                    uuid=uuid,
                    split=split,
                    features=features,
                    mask=target_mask
                )

                status = "extracted"

                extracted_count += 1

                del pre_fire
                del post_fire

            elapsed = time.time() - sample_start

            file_size_mib = (
                output_path.stat().st_size / (1024 ** 2)
            )

            records.append({
                "sample_id": sample_id,
                "uuid": uuid,
                "split": split,
                "spatial_group": row.spatial_group,
                "status": status,
                "output_path": output_path.relative_to(ROOT_DIR).as_posix(),
                "feature_shape": str(tuple(features.shape)),
                "file_size_mib": file_size_mib,
                "elapsed_seconds": elapsed
            })

            print(
                f"[{index:03d}/{len(dataset)}] "
                f"{split:10s} | "
                f"{status.upper():9s} | "
                f"{sample_id} | "
                f"{elapsed:.2f}s",
                flush=True
            )

            del features
            del target_mask
            del mask_array

            gc.collect()

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS_DIR / "embedding_manifest.csv",
        index=False
    )

    print("\nVerifying embedding files...")

    for split in SPLITS:

        expected_ids = set(
            dataset.loc[
                dataset["split"] == split,
                "sample_id"
            ]
        )

        actual_ids = {
            path.stem
            for path in (OUTPUT_DIR / split).glob("*.pt")
        }

        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids

        assert not missing_ids, (
            f"Missing embeddings in {split}: {missing_ids}"
        )

        assert not unexpected_ids, (
            f"Unexpected embeddings in {split}: {unexpected_ids}"
        )

        print(
            f"{split:10s}: "
            f"{len(actual_ids)} embeddings | PASSED"
        )

    total_size_mib = results["file_size_mib"].sum()
    total_elapsed = time.time() - start_time

    assert existing_count + extracted_count == len(dataset)

    summary = pd.DataFrame([
        {
            "total_samples": len(dataset),
            "existing_embeddings": existing_count,
            "new_embeddings": extracted_count,
            "total_size_mib": total_size_mib,
            "elapsed_seconds": total_elapsed,
            "device": str(DEVICE),
            "cpu_threads": NUM_THREADS
        }
    ])

    summary.to_csv(
        RESULTS_DIR / "extraction_summary.csv",
        index=False
    )

    print("\nEmbedding Extraction Summary")
    print("Total samples:", len(dataset))
    print("Existing embeddings:", existing_count)
    print("Newly extracted embeddings:", extracted_count)
    print("Total storage:", f"{total_size_mib:.2f} MiB")
    print("Total time:", f"{total_elapsed:.2f} seconds")

    print("\nSaved embeddings:", OUTPUT_DIR)
    print("Saved results:", RESULTS_DIR)
    print("\nEmbedding extraction completed.")


if __name__ == "__main__":
    main()