import time

import numpy as np

from backend.data_loader import (
    list_wildfires,
    get_wildfire_info,
    load_images
)

from backend.segmentation import (
    run_segmentation
)


NIR_BAND_INDEX = 7
RED_BAND_INDEX = 3

EXPECTED_MAP_SHAPE = (512, 512)


def calculate_ndvi_image(image):

    nir = image[:, :, NIR_BAND_INDEX].astype(
        np.float32
    )

    red = image[:, :, RED_BAND_INDEX].astype(
        np.float32
    )

    denominator = nir + red

    valid = (
        np.any(image != 0, axis=-1)
        & np.isfinite(denominator)
        & (denominator != 0)
    )

    ndvi = np.full(
        denominator.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        nir - red,
        denominator,
        out=ndvi,
        where=valid
    )

    return ndvi


def run_ndvi(demo_id):

    pre_fire, post_fire = load_images(demo_id)

    calculation_start = time.perf_counter()

    ndvi_pre = calculate_ndvi_image(
        pre_fire
    )

    ndvi_post = calculate_ndvi_image(
        post_fire
    )

    ndvi_change = ndvi_post - ndvi_pre

    valid_mask = (
        np.isfinite(ndvi_pre)
        & np.isfinite(ndvi_post)
        & np.isfinite(ndvi_change)
    )

    if not valid_mask.any():

        raise ValueError(
            f"No valid NDVI pixels available for {demo_id}"
        )

    calculation_seconds = (
        time.perf_counter() - calculation_start
    )

    assert ndvi_pre.shape == EXPECTED_MAP_SHAPE
    assert ndvi_post.shape == EXPECTED_MAP_SHAPE
    assert ndvi_change.shape == EXPECTED_MAP_SHAPE

    assert np.all(
        np.abs(ndvi_pre[valid_mask]) <= 1.000001
    )

    assert np.all(
        np.abs(ndvi_post[valid_mask]) <= 1.000001
    )

    assert np.all(
        np.abs(ndvi_change[valid_mask]) <= 2.000001
    )

    return {
        "ndvi_pre": ndvi_pre,
        "ndvi_post": ndvi_post,
        "ndvi_change": ndvi_change,
        "valid_mask": valid_mask,
        "calculation_seconds": calculation_seconds
    }


def summarize_ndvi_region(
    ndvi_pre,
    ndvi_post,
    ndvi_change,
    region_mask,
    pixel_area_ha
):

    pixel_count = int(region_mask.sum())

    if pixel_count == 0:

        return {
            "pixel_count": 0,
            "area_ha": 0.0,
            "mean_ndvi_pre": None,
            "mean_ndvi_post": None,
            "mean_ndvi_change": None,
            "median_ndvi_change": None,
            "std_ndvi_change": None,
            "min_ndvi_change": None,
            "max_ndvi_change": None,
            "ndvi_decrease_percentage": None,
            "ndvi_increase_percentage": None,
            "ndvi_unchanged_percentage": None
        }

    pre_values = ndvi_pre[region_mask]

    post_values = ndvi_post[region_mask]

    change_values = ndvi_change[region_mask]

    decrease_pixels = int(
        (change_values < 0).sum()
    )

    increase_pixels = int(
        (change_values > 0).sum()
    )

    unchanged_pixels = int(
        (change_values == 0).sum()
    )

    return {
        "pixel_count": pixel_count,

        "area_ha": round(
            pixel_count * pixel_area_ha, 2
        ),

        "mean_ndvi_pre": round(
            float(pre_values.mean()), 6
        ),

        "mean_ndvi_post": round(
            float(post_values.mean()), 6
        ),

        "mean_ndvi_change": round(
            float(change_values.mean()), 6
        ),

        "median_ndvi_change": round(
            float(np.median(change_values)), 6
        ),

        "std_ndvi_change": round(
            float(change_values.std()), 6
        ),

        "min_ndvi_change": round(
            float(change_values.min()), 6
        ),

        "max_ndvi_change": round(
            float(change_values.max()), 6
        ),

        "ndvi_decrease_percentage": round(
            decrease_pixels / pixel_count * 100, 4
        ),

        "ndvi_increase_percentage": round(
            increase_pixels / pixel_count * 100, 4
        ),

        "ndvi_unchanged_percentage": round(
            unchanged_pixels / pixel_count * 100, 4
        )
    }


def calculate_ndvi(demo_id):

    info = get_wildfire_info(demo_id)

    analysis = run_ndvi(demo_id)

    ndvi_pre = analysis["ndvi_pre"]

    ndvi_post = analysis["ndvi_post"]

    ndvi_change = analysis["ndvi_change"]

    valid = analysis["valid_mask"]

    pixel_area_ha = info["pixel_area_ha"]

    total_pixels = int(ndvi_change.size)

    valid_pixels = int(valid.sum())

    statistics = summarize_ndvi_region(
        ndvi_pre,
        ndvi_post,
        ndvi_change,
        valid,
        pixel_area_ha
    )

    return {
        "demo_id": demo_id,
        "display_name": info["display_name"],
        "method": "Normalized Difference Vegetation Index",
        "nir_band": "B08",
        "red_band": "B04",

        "change_definition": (
            "Post-fire NDVI minus pre-fire NDVI"
        ),

        "total_pixels": total_pixels,

        "valid_pixels": valid_pixels,

        "valid_pixel_percentage": round(
            valid_pixels / total_pixels * 100, 4
        ),

        "statistics": statistics,

        "calculation_seconds": round(
            analysis["calculation_seconds"], 6
        ),

        "interpretation_note": (
            "Negative NDVI change indicates a decrease "
            "in NDVI between the two acquisitions. "
            "Seasonality, atmospheric conditions, "
            "agricultural activity and other environmental "
            "changes may also affect NDVI. "
            "NDVI decrease alone does not establish "
            "wildfire-caused vegetation loss."
        )
    }


def analyze_burned_area_ndvi(demo_id):

    analysis_start = time.perf_counter()

    info = get_wildfire_info(demo_id)

    ndvi_analysis = run_ndvi(demo_id)

    segmentation = run_segmentation(demo_id)

    ndvi_pre = ndvi_analysis["ndvi_pre"]

    ndvi_post = ndvi_analysis["ndvi_post"]

    ndvi_change = ndvi_analysis["ndvi_change"]

    common_valid_mask = (
        ndvi_analysis["valid_mask"]
        & segmentation["valid_mask"]
    )

    if not common_valid_mask.any():

        raise ValueError(
            f"No common valid pixels for {demo_id}"
        )

    predicted_burned_mask = (
        segmentation["burned_mask"]
        & common_valid_mask
    )

    predicted_unburned_mask = (
        ~segmentation["burned_mask"]
        & common_valid_mask
    )

    assert not np.any(
        predicted_burned_mask
        & predicted_unburned_mask
    )

    assert (
        predicted_burned_mask.sum()
        + predicted_unburned_mask.sum()
        == common_valid_mask.sum()
    )

    pixel_area_ha = info["pixel_area_ha"]

    burned_statistics = summarize_ndvi_region(
        ndvi_pre,
        ndvi_post,
        ndvi_change,
        predicted_burned_mask,
        pixel_area_ha
    )

    unburned_statistics = summarize_ndvi_region(
        ndvi_pre,
        ndvi_post,
        ndvi_change,
        predicted_unburned_mask,
        pixel_area_ha
    )

    overall_statistics = summarize_ndvi_region(
        ndvi_pre,
        ndvi_post,
        ndvi_change,
        common_valid_mask,
        pixel_area_ha
    )

    burned_change = (
        burned_statistics["mean_ndvi_change"]
    )

    unburned_change = (
        unburned_statistics["mean_ndvi_change"]
    )

    if (
        burned_change is not None
        and unburned_change is not None
    ):

        change_difference = round(
            burned_change - unburned_change, 6
        )

    else:

        change_difference = None

    analysis_seconds = (
        time.perf_counter() - analysis_start
    )

    return {
        "demo_id": demo_id,
        "display_name": info["display_name"],

        "method": (
            "NDVI analysis using AI-predicted "
            "burned and unburned regions"
        ),

        "segmentation_source": (
            "Live TerraMind wildfire decoder inference"
        ),

        "change_definition": (
            "Post-fire NDVI minus pre-fire NDVI"
        ),

        "overall_statistics": overall_statistics,

        "predicted_burned_statistics": (
            burned_statistics
        ),

        "predicted_unburned_statistics": (
            unburned_statistics
        ),

        "burned_minus_unburned_mean_ndvi_change": (
            change_difference
        ),

        "common_valid_pixels": int(
            common_valid_mask.sum()
        ),

        "common_valid_pixel_percentage": round(
            common_valid_mask.sum()
            / common_valid_mask.size * 100, 4
        ),

        "decoder_inference_seconds": round(
            segmentation["inference_seconds"], 6
        ),

        "ndvi_calculation_seconds": round(
            ndvi_analysis["calculation_seconds"], 6
        ),

        "total_analysis_seconds": round(
            analysis_seconds, 6
        ),

        "interpretation_note": (
            "Burned and unburned regions are based "
            "on AI predictions, not ground truth. "
            "Differences in NDVI change describe "
            "observed spectral variation and do not "
            "establish causal vegetation loss or "
            "validated burn severity."
        )
    }


def format_value(value, decimals=4):

    if value is None:

        return "N/A"

    return f"{value:.{decimals}f}"


def print_region_statistics(title, statistics):

    print(f"\n{title}")

    print(
        "Area:",
        f"{statistics['area_ha']:.2f} ha"
    )

    print(
        "Mean pre-fire NDVI:",
        format_value(
            statistics["mean_ndvi_pre"]
        )
    )

    print(
        "Mean post-fire NDVI:",
        format_value(
            statistics["mean_ndvi_post"]
        )
    )

    print(
        "Mean NDVI change:",
        format_value(
            statistics["mean_ndvi_change"]
        )
    )

    print(
        "Pixels with NDVI decrease:",
        format_value(
            statistics["ndvi_decrease_percentage"],
            decimals=2
        ),
        "%"
    )

    print(
        "Pixels with NDVI increase:",
        format_value(
            statistics["ndvi_increase_percentage"],
            decimals=2
        ),
        "%"
    )


def main():

    print("Wildfire NDVI Analysis Test")

    print("NIR band: B08")
    print("Red band: B04")

    print(
        "Change definition: "
        "Post-fire NDVI minus pre-fire NDVI"
    )

    wildfires = list_wildfires()

    print("Available wildfires:", len(wildfires))

    calculation_times = []

    for wildfire in wildfires:

        demo_id = wildfire["demo_id"]

        print(f"\nAnalyzing {demo_id}")

        result = calculate_ndvi(demo_id)

        regional_result = analyze_burned_area_ndvi(
            demo_id
        )

        calculation_times.append(
            result["calculation_seconds"]
        )

        print_region_statistics(
            "Entire image",
            result["statistics"]
        )

        print_region_statistics(
            "AI-predicted burned region",
            regional_result[
                "predicted_burned_statistics"
            ]
        )

        print_region_statistics(
            "AI-predicted unburned region",
            regional_result[
                "predicted_unburned_statistics"
            ]
        )

        print(
            "\nBurned minus unburned "
            "mean NDVI change:",
            format_value(
                regional_result[
                    "burned_minus_unburned_mean_ndvi_change"
                ]
            )
        )

        print(
            "NDVI calculation time:",
            f"{result['calculation_seconds']:.4f}s"
        )

        print(
            "Combined analysis time:",
            f"{regional_result['total_analysis_seconds']:.4f}s"
        )

        print("Status: PASSED")

    print(
        "\nMean NDVI calculation time:",
        f"{np.mean(calculation_times):.4f}s"
    )

    print("\nAll wildfire samples analyzed successfully.")

    print("Live NDVI analysis verification: PASSED")

    print("No precomputed NDVI results used.")

    print("No ground truth used for regional NDVI analysis.")


if __name__ == "__main__":
    main()
