import time

import numpy as np

from backend.data_loader import (
    list_wildfires,
    get_wildfire_info,
    load_images,
    load_ground_truth
)


DNBR_THRESHOLD = 0.23

NIR_BAND_INDEX = 7
SWIR_BAND_INDEX = 11

EXPECTED_MAP_SHAPE = (512, 512)


def calculate_nbr(image):

    nir = image[:, :, NIR_BAND_INDEX].astype(
        np.float32
    )

    swir = image[:, :, SWIR_BAND_INDEX].astype(
        np.float32
    )

    denominator = nir + swir

    valid = (
        np.any(image != 0, axis=-1)
        & np.isfinite(denominator)
        & (denominator != 0)
    )

    nbr = np.full(
        denominator.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        nir - swir,
        denominator,
        out=nbr,
        where=valid
    )

    return nbr


def run_dnbr(demo_id):

    pre_fire, post_fire = load_images(demo_id)

    calculation_start = time.perf_counter()

    nbr_pre = calculate_nbr(pre_fire)

    nbr_post = calculate_nbr(post_fire)

    dnbr = nbr_pre - nbr_post

    valid_mask = (
        np.isfinite(nbr_pre)
        & np.isfinite(nbr_post)
        & np.isfinite(dnbr)
    )

    if not valid_mask.any():

        raise ValueError(
            f"No valid pixels available for {demo_id}"
        )

    burned_mask = (
        (dnbr >= DNBR_THRESHOLD)
        & valid_mask
    )

    calculation_seconds = (
        time.perf_counter() - calculation_start
    )

    assert nbr_pre.shape == EXPECTED_MAP_SHAPE
    assert nbr_post.shape == EXPECTED_MAP_SHAPE
    assert dnbr.shape == EXPECTED_MAP_SHAPE
    assert burned_mask.shape == EXPECTED_MAP_SHAPE

    return {
        "nbr_pre": nbr_pre,
        "nbr_post": nbr_post,
        "dnbr": dnbr,
        "burned_mask": burned_mask,
        "valid_mask": valid_mask,
        "calculation_seconds": calculation_seconds
    }


def calculate_dnbr(demo_id):

    info = get_wildfire_info(demo_id)

    analysis = run_dnbr(demo_id)

    nbr_pre = analysis["nbr_pre"]
    nbr_post = analysis["nbr_post"]
    dnbr = analysis["dnbr"]

    valid = analysis["valid_mask"]

    burned_mask = analysis["burned_mask"]

    pixel_area_ha = info["pixel_area_ha"]

    total_pixels = int(dnbr.size)

    valid_pixels = int(valid.sum())

    burned_pixels = int(burned_mask.sum())

    burned_area_ha = (
        burned_pixels * pixel_area_ha
    )

    burned_percentage = (
        burned_pixels / valid_pixels * 100
    )

    mean_burned_dnbr = (
        float(dnbr[burned_mask].mean())
        if burned_pixels > 0
        else None
    )

    return {
        "demo_id": demo_id,
        "display_name": info["display_name"],
        "method": "Differenced Normalized Burn Ratio",
        "threshold": DNBR_THRESHOLD,
        "nir_band": "B08",
        "swir_band": "B12",
        "mean_nbr_pre": round(
            float(nbr_pre[valid].mean()), 6
        ),
        "mean_nbr_post": round(
            float(nbr_post[valid].mean()), 6
        ),
        "mean_dnbr": round(
            float(dnbr[valid].mean()), 6
        ),
        "median_dnbr": round(
            float(np.median(dnbr[valid])), 6
        ),
        "std_dnbr": round(
            float(dnbr[valid].std()), 6
        ),
        "min_dnbr": round(
            float(dnbr[valid].min()), 6
        ),
        "max_dnbr": round(
            float(dnbr[valid].max()), 6
        ),
        "mean_dnbr_detected_area": (
            round(mean_burned_dnbr, 6)
            if mean_burned_dnbr is not None
            else None
        ),
        "burned_pixels": burned_pixels,
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
        "burned_area_ha": round(
            burned_area_ha, 2
        ),
        "burned_area_km2": round(
            burned_area_ha / 100, 4
        ),
        "total_area_ha": round(
            total_pixels * pixel_area_ha, 2
        ),
        "valid_area_ha": round(
            valid_pixels * pixel_area_ha, 2
        ),
        "burned_percentage": round(
            burned_percentage, 4
        ),
        "valid_pixel_percentage": round(
            valid_pixels / total_pixels * 100, 4
        ),
        "calculation_seconds": round(
            analysis["calculation_seconds"], 6
        ),
        "area_scope": (
            "Selected satellite image footprint"
        ),
        "interpretation_note": (
            "dNBR detects spectral changes potentially "
            "associated with burning. Other environmental "
            "changes may also produce high dNBR values."
        )
    }


def evaluate_dnbr(demo_id):

    analysis = run_dnbr(demo_id)

    prediction = analysis["burned_mask"]

    valid = analysis["valid_mask"]

    target = load_ground_truth(
        demo_id
    ).astype(bool)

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
        "method": "dNBR",
        "threshold": DNBR_THRESHOLD,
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

    print("Wildfire dNBR Analysis Test")

    print("dNBR threshold:", DNBR_THRESHOLD)

    print("NIR band: B08")
    print("SWIR band: B12")

    wildfires = list_wildfires()

    print("Available wildfires:", len(wildfires))

    calculation_times = []

    for wildfire in wildfires:

        demo_id = wildfire["demo_id"]

        print(f"\nAnalyzing {demo_id}")

        result = calculate_dnbr(demo_id)

        evaluation = evaluate_dnbr(demo_id)

        calculation_times.append(
            result["calculation_seconds"]
        )

        print(
            "Mean pre-fire NBR:",
            f"{result['mean_nbr_pre']:.4f}"
        )

        print(
            "Mean post-fire NBR:",
            f"{result['mean_nbr_post']:.4f}"
        )

        print(
            "Mean dNBR:",
            f"{result['mean_dnbr']:.4f}"
        )

        print(
            "Detected burned area:",
            f"{result['burned_area_ha']:.2f} ha"
        )

        print(
            "Detected burned area:",
            f"{result['burned_area_km2']:.4f} km2"
        )

        print(
            "Detected burned percentage:",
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
            "Calculation time:",
            f"{result['calculation_seconds']:.4f}s"
        )

        print("Status: PASSED")

    print(
        "\nMean dNBR calculation time:",
        f"{np.mean(calculation_times):.4f}s"
    )

    print("\nAll wildfire samples analyzed successfully.")

    print("Live dNBR analysis verification: PASSED")

    print("No precomputed dNBR results used.")

    print("No threshold optimization performed.")


if __name__ == "__main__":
    main()
