from functools import lru_cache
import time

import numpy as np
import torch

from scripts.decoder import WildfireDecoder

from backend.data_loader import (
    MODEL_PATH,
    list_wildfires,
    get_wildfire_info,
    load_images,
    load_embedding,
    load_ground_truth
)


DEVICE = torch.device("cpu")

AI_THRESHOLD = 0.50

NUM_THREADS = 2

EXPECTED_MASK_SHAPE = (512, 512)

torch.set_num_threads(NUM_THREADS)


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = WildfireDecoder().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad = False

    return model


def get_valid_pixel_mask(demo_id):

    pre_fire, post_fire = load_images(demo_id)

    pre_nir = pre_fire[:, :, 7].astype(np.float32)
    pre_swir = pre_fire[:, :, 11].astype(np.float32)

    post_nir = post_fire[:, :, 7].astype(np.float32)
    post_swir = post_fire[:, :, 11].astype(np.float32)

    valid = (
        np.any(pre_fire != 0, axis=-1)
        & np.any(post_fire != 0, axis=-1)
        & np.isfinite(pre_nir + pre_swir)
        & np.isfinite(post_nir + post_swir)
        & ((pre_nir + pre_swir) != 0)
        & ((post_nir + post_swir) != 0)
    )

    if not valid.any():

        raise ValueError(
            f"No valid pixels available for {demo_id}"
        )

    return valid


def run_segmentation(demo_id):

    model = load_model()

    features = (
        load_embedding(demo_id)
        .unsqueeze(0)
        .to(DEVICE)
        .contiguous()
    )

    assert features.shape == (1, 1536, 32, 32)

    inference_start = time.perf_counter()

    with torch.inference_mode():

        logits = model(features)

        assert logits.shape == (1, 1, 512, 512)

        probabilities = (
            torch.sigmoid(logits)
            .squeeze(0)
            .squeeze(0)
            .cpu()
            .numpy()
        )

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    assert probabilities.shape == EXPECTED_MASK_SHAPE

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Invalid model probabilities for {demo_id}"
        )

    valid = get_valid_pixel_mask(demo_id)

    burned_mask = (
        (probabilities >= AI_THRESHOLD)
        & valid
    )

    return {
        "probabilities": probabilities,
        "burned_mask": burned_mask,
        "valid_mask": valid,
        "inference_seconds": inference_seconds
    }


def predict_burned_area(demo_id):

    info = get_wildfire_info(demo_id)

    segmentation = run_segmentation(demo_id)

    burned_mask = segmentation["burned_mask"]

    valid_mask = segmentation["valid_mask"]

    pixel_area_ha = info["pixel_area_ha"]

    total_pixels = int(burned_mask.size)

    valid_pixels = int(valid_mask.sum())

    burned_pixels = int(burned_mask.sum())

    burned_area_ha = (
        burned_pixels * pixel_area_ha
    )

    valid_area_ha = (
        valid_pixels * pixel_area_ha
    )

    total_area_ha = (
        total_pixels * pixel_area_ha
    )

    burned_percentage = (
        burned_pixels / valid_pixels * 100
    )

    return {
        "demo_id": demo_id,
        "display_name": info["display_name"],
        "method": "TerraMind + Wildfire Decoder",
        "threshold": AI_THRESHOLD,
        "burned_pixels": burned_pixels,
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
        "burned_area_ha": round(burned_area_ha, 2),
        "burned_area_km2": round(
            burned_area_ha / 100, 4
        ),
        "total_area_ha": round(total_area_ha, 2),
        "valid_area_ha": round(valid_area_ha, 2),
        "burned_percentage": round(
            burned_percentage, 4
        ),
        "valid_pixel_percentage": round(
            valid_pixels / total_pixels * 100, 4
        ),
        "decoder_inference_seconds": round(
            segmentation["inference_seconds"], 4
        ),
        "area_scope": "Selected satellite image footprint",
        "inference_type": "Live decoder inference from cached TerraMind embeddings"
    }


def evaluate_segmentation(demo_id):

    segmentation = run_segmentation(demo_id)

    prediction = segmentation["burned_mask"]

    valid = segmentation["valid_mask"]

    target = load_ground_truth(demo_id).astype(bool)

    info = get_wildfire_info(demo_id)

    pixel_area_ha = info["pixel_area_ha"]

    tp = int(
        (prediction & target & valid).sum()
    )

    fp = int(
        (prediction & ~target & valid).sum()
    )

    fn = int(
        (~prediction & target & valid).sum()
    )

    tn = int(
        (~prediction & ~target & valid).sum()
    )

    eps = 1e-8

    precision = tp / (tp + fp + eps)

    recall = tp / (tp + fn + eps)

    f1 = (
        2 * precision * recall
        / (precision + recall + eps)
    )

    iou = tp / (tp + fp + fn + eps)

    fpr = fp / (fp + tn + eps)

    ground_truth_area_ha = (
        int((target & valid).sum())
        * pixel_area_ha
    )

    predicted_area_ha = (
        int(prediction.sum())
        * pixel_area_ha
    )

    area_error_ha = (
        predicted_area_ha - ground_truth_area_ha
    )

    return {
        "demo_id": demo_id,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "iou": round(iou, 6),
        "fpr": round(fpr, 6),
        "true_positive_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
        "true_negative_pixels": tn,
        "ground_truth_area_ha": round(
            ground_truth_area_ha, 2
        ),
        "predicted_area_ha": round(
            predicted_area_ha, 2
        ),
        "area_error_ha": round(
            area_error_ha, 2
        )
    }


def main():

    print("Wildfire AI Segmentation Test")

    print("Device:", DEVICE)

    print("AI threshold:", AI_THRESHOLD)

    print("CPU threads:", torch.get_num_threads())

    model = load_model()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Model loaded successfully.")

    print(
        "Model parameters:",
        f"{parameter_count:,}"
    )

    wildfires = list_wildfires()

    print("Available wildfires:", len(wildfires))

    inference_times = []

    for wildfire in wildfires:

        demo_id = wildfire["demo_id"]

        print(f"\nAnalyzing {demo_id}")

        result = predict_burned_area(demo_id)

        evaluation = evaluate_segmentation(demo_id)

        inference_times.append(
            result["decoder_inference_seconds"]
        )

        print(
            "Predicted burned area:",
            f"{result['burned_area_ha']:.2f} ha"
        )

        print(
            "Predicted burned area:",
            f"{result['burned_area_km2']:.4f} km2"
        )

        print(
            "Predicted burned percentage:",
            f"{result['burned_percentage']:.2f}%"
        )

        print(
            "Ground truth area:",
            f"{evaluation['ground_truth_area_ha']:.2f} ha"
        )

        print(
            "Area error:",
            f"{evaluation['area_error_ha']:+.2f} ha"
        )

        print(
            "Precision:",
            f"{evaluation['precision']:.4f}"
        )

        print(
            "Recall:",
            f"{evaluation['recall']:.4f}"
        )

        print(
            "F1:",
            f"{evaluation['f1']:.4f}"
        )

        print(
            "IoU:",
            f"{evaluation['iou']:.4f}"
        )

        print(
            "FPR:",
            f"{evaluation['fpr']:.4f}"
        )

        print(
            "Decoder inference:",
            f"{result['decoder_inference_seconds']:.4f}s"
        )

        print("Status: PASSED")

    print(
        "\nMean decoder inference time:",
        f"{np.mean(inference_times):.4f}s"
    )

    print("\nAll wildfire samples analyzed successfully.")

    print("Live AI segmentation verification: PASSED")

    print("No model retraining performed.")

    print("No precomputed predictions used.")


if __name__ == "__main__":
    main()
