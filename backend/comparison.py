import time

import numpy as np

from backend.data_loader import (
    list_wildfires,
    get_wildfire_info
)

from backend.segmentation import (
    predict_burned_area,
    evaluate_segmentation
)

from backend.dnbr import (
    calculate_dnbr,
    evaluate_dnbr
)

from backend.ndvi import (
    analyze_burned_area_ndvi
)


def select_better_method(ai_value, dnbr_value, higher_is_better=True):

    if np.isclose(
        ai_value,
        dnbr_value,
        atol=1e-8,
        rtol=0
    ):

        return "Tie"

    if higher_is_better:

        return "AI" if ai_value > dnbr_value else "dNBR"

    return "AI" if ai_value < dnbr_value else "dNBR"


def compare_detection_methods(demo_id):

    start_time = time.perf_counter()

    info = get_wildfire_info(demo_id)

    ai = evaluate_segmentation(demo_id)

    dnbr = evaluate_dnbr(demo_id)

    if (
        ai["ground_truth_area_ha"]
        != dnbr["ground_truth_area_ha"]
    ):

        raise ValueError(
            "AI and dNBR reference areas do not match."
        )

    ai_valid_pixels = sum(
        ai[key]
        for key in [
            "true_positive_pixels",
            "false_positive_pixels",
            "false_negative_pixels",
            "true_negative_pixels"
        ]
    )

    dnbr_valid_pixels = sum(
        dnbr[key]
        for key in [
            "true_positive_pixels",
            "false_positive_pixels",
            "false_negative_pixels",
            "true_negative_pixels"
        ]
    )

    if ai_valid_pixels != dnbr_valid_pixels:

        raise ValueError(
            "AI and dNBR valid pixel counts do not match."
        )

    ai_absolute_error = abs(
        ai["area_error_ha"]
    )

    dnbr_absolute_error = abs(
        dnbr["area_error_ha"]
    )

    comparison = {
        "f1_difference": round(
            ai["f1"] - dnbr["f1"], 6
        ),

        "iou_difference": round(
            ai["iou"] - dnbr["iou"], 6
        ),

        "precision_difference": round(
            ai["precision"] - dnbr["precision"], 6
        ),

        "recall_difference": round(
            ai["recall"] - dnbr["recall"], 6
        ),

        "fpr_difference": round(
            ai["fpr"] - dnbr["fpr"], 6
        ),

        "predicted_area_difference_ha": round(
            ai["predicted_area_ha"]
            - dnbr["predicted_area_ha"], 2
        ),

        "absolute_area_error_reduction_ha": round(
            dnbr_absolute_error
            - ai_absolute_error, 2
        ),

        "better_f1": select_better_method(
            ai["f1"],
            dnbr["f1"]
        ),

        "better_iou": select_better_method(
            ai["iou"],
            dnbr["iou"]
        ),

        "better_precision": select_better_method(
            ai["precision"],
            dnbr["precision"]
        ),

        "better_recall": select_better_method(
            ai["recall"],
            dnbr["recall"]
        ),

        "lower_fpr": select_better_method(
            ai["fpr"],
            dnbr["fpr"],
            higher_is_better=False
        ),

        "better_area_estimation": select_better_method(
            ai_absolute_error,
            dnbr_absolute_error,
            higher_is_better=False
        )
    }

    return {
        "demo_id": demo_id,
        "display_name": info["display_name"],

        "ground_truth_area_ha": (
            ai["ground_truth_area_ha"]
        ),

        "valid_pixels": ai_valid_pixels,

        "ai": ai,

        "dnbr": dnbr,

        "comparison": comparison,

        "primary_comparison_metric": "F1",

        "preferred_method_by_f1": (
            comparison["better_f1"]
        ),

        "analysis_seconds": round(
            time.perf_counter() - start_time, 6
        ),

        "interpretation_note": (
            "Performance is evaluated against the "
            "available CaBuAr reference mask. "
            "The preferred method depends on the "
            "selected metric. Results apply only "
            "to this satellite image footprint."
        )
    }


def summarize_wildfire(demo_id):

    info = get_wildfire_info(demo_id)

    ai = predict_burned_area(demo_id)

    dnbr = calculate_dnbr(demo_id)

    ndvi = analyze_burned_area_ndvi(demo_id)

    burned_ndvi = ndvi[
        "predicted_burned_statistics"
    ]

    unburned_ndvi = ndvi[
        "predicted_unburned_statistics"
    ]

    overall_ndvi = ndvi[
        "overall_statistics"
    ]

    return {
        "demo_id": demo_id,

        "display_name": info["display_name"],

        "latitude": info["latitude"],

        "longitude": info["longitude"],

        "pre_fire_timestamp": (
            info["pre_fire_timestamp"]
        ),

        "post_fire_timestamp": (
            info["post_fire_timestamp"]
        ),

        "total_image_area_ha": ai[
            "total_area_ha"
        ],

        "ai_burned_area_ha": ai[
            "burned_area_ha"
        ],

        "ai_burned_percentage": ai[
            "burned_percentage"
        ],

        "dnbr_burned_area_ha": dnbr[
            "burned_area_ha"
        ],

        "dnbr_burned_percentage": dnbr[
            "burned_percentage"
        ],

        "mean_dnbr": dnbr[
            "mean_dnbr"
        ],

        "mean_ndvi_change": overall_ndvi[
            "mean_ndvi_change"
        ],

        "burned_mean_ndvi_pre": burned_ndvi[
            "mean_ndvi_pre"
        ],

        "burned_mean_ndvi_post": burned_ndvi[
            "mean_ndvi_post"
        ],

        "burned_mean_ndvi_change": burned_ndvi[
            "mean_ndvi_change"
        ],

        "burned_ndvi_decrease_percentage": burned_ndvi[
            "ndvi_decrease_percentage"
        ],

        "unburned_mean_ndvi_change": unburned_ndvi[
            "mean_ndvi_change"
        ],

        "burned_minus_unburned_ndvi_change": ndvi[
            "burned_minus_unburned_mean_ndvi_change"
        ]
    }


def rank_wildfires(summaries, metric, descending=True):

    valid_summaries = [
        sample
        for sample in summaries
        if sample[metric] is not None
    ]

    ranked = sorted(
        valid_summaries,
        key=lambda sample: sample[metric],
        reverse=descending
    )

    return [
        {
            "rank": index,

            "demo_id": sample["demo_id"],

            "display_name": sample["display_name"],

            "value": sample[metric]
        }
        for index, sample in enumerate(
            ranked,
            start=1
        )
    ]


def compare_wildfires(demo_ids):

    start_time = time.perf_counter()

    if not isinstance(demo_ids, (list, tuple)):

        raise TypeError(
            "demo_ids must be a list or tuple."
        )

    if len(demo_ids) < 2:

        raise ValueError(
            "At least two wildfire IDs are required."
        )

    if len(demo_ids) != len(set(demo_ids)):

        raise ValueError(
            "Duplicate wildfire IDs are not allowed."
        )

    for demo_id in demo_ids:

        get_wildfire_info(demo_id)

    summaries = [
        summarize_wildfire(demo_id)
        for demo_id in demo_ids
    ]

    rankings = {
        "ai_burned_area": rank_wildfires(
            summaries,
            "ai_burned_area_ha",
            descending=True
        ),

        "dnbr_burned_area": rank_wildfires(
            summaries,
            "dnbr_burned_area_ha",
            descending=True
        ),

        "mean_dnbr": rank_wildfires(
            summaries,
            "mean_dnbr",
            descending=True
        ),

        "largest_burned_region_ndvi_decrease": (
            rank_wildfires(
                [
                    sample
                    for sample in summaries
                    if (
                        sample["burned_mean_ndvi_change"]
                        is not None
                        and sample["burned_mean_ndvi_change"] < 0
                    )
                ],
                "burned_mean_ndvi_change",
                descending=False
            )
        ),

        "largest_burned_unburned_ndvi_contrast": (
            rank_wildfires(
                summaries,
                "burned_minus_unburned_ndvi_change",
                descending=False
            )
        )
    }

    total_ai_area = sum(
        sample["ai_burned_area_ha"]
        for sample in summaries
    )

    total_dnbr_area = sum(
        sample["dnbr_burned_area_ha"]
        for sample in summaries
    )

    total_image_area = sum(
        sample["total_image_area_ha"]
        for sample in summaries
    )

    return {
        "sample_count": len(summaries),

        "samples": summaries,

        "rankings": rankings,

        "combined_statistics": {
            "total_image_area_ha": round(
                total_image_area, 2
            ),

            "total_ai_burned_area_ha": round(
                total_ai_area, 2
            ),

            "total_dnbr_burned_area_ha": round(
                total_dnbr_area, 2
            ),

            "mean_ai_burned_area_ha": round(
                total_ai_area / len(summaries), 2
            ),

            "mean_dnbr_burned_area_ha": round(
                total_dnbr_area / len(summaries), 2
            )
        },

        "analysis_seconds": round(
            time.perf_counter() - start_time, 6
        ),

        "interpretation_note": (
            "Comparisons apply to the selected "
            "non-overlapping satellite image footprints. "
            "Estimated burned areas are not necessarily "
            "the total areas of the corresponding "
            "wildfire events. NDVI and dNBR differences "
            "are spectral indicators, not independently "
            "validated burn severity measurements."
        )
    }


def aggregate_method_metrics(comparisons, method):

    tp = sum(
        sample[method]["true_positive_pixels"]
        for sample in comparisons
    )

    fp = sum(
        sample[method]["false_positive_pixels"]
        for sample in comparisons
    )

    fn = sum(
        sample[method]["false_negative_pixels"]
        for sample in comparisons
    )

    tn = sum(
        sample[method]["true_negative_pixels"]
        for sample in comparisons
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

    macro_f1 = np.mean([
        sample[method]["f1"]
        for sample in comparisons
    ])

    macro_iou = np.mean([
        sample[method]["iou"]
        for sample in comparisons
    ])

    area_mae = np.mean([
        abs(sample[method]["area_error_ha"])
        for sample in comparisons
    ])

    return {
        "sample_count": len(comparisons),

        "global_precision": round(
            precision, 6
        ),

        "global_recall": round(
            recall, 6
        ),

        "global_f1": round(
            f1, 6
        ),

        "global_iou": round(
            iou, 6
        ),

        "global_fpr": round(
            fpr, 6
        ),

        "macro_f1": round(
            float(macro_f1), 6
        ),

        "macro_iou": round(
            float(macro_iou), 6
        ),

        "burned_area_mae_ha": round(
            float(area_mae), 2
        ),

        "true_positive_pixels": tp,

        "false_positive_pixels": fp,

        "false_negative_pixels": fn,

        "true_negative_pixels": tn
    }


def compare_all_wildfires():

    start_time = time.perf_counter()

    demo_ids = [
        sample["demo_id"]
        for sample in list_wildfires()
    ]

    regional_comparison = compare_wildfires(
        demo_ids
    )

    method_comparisons = [
        compare_detection_methods(demo_id)
        for demo_id in demo_ids
    ]

    ai_global = aggregate_method_metrics(
        method_comparisons,
        "ai"
    )

    dnbr_global = aggregate_method_metrics(
        method_comparisons,
        "dnbr"
    )

    ai_wins = sum(
        sample["preferred_method_by_f1"] == "AI"
        for sample in method_comparisons
    )

    dnbr_wins = sum(
        sample["preferred_method_by_f1"] == "dNBR"
        for sample in method_comparisons
    )

    ties = sum(
        sample["preferred_method_by_f1"] == "Tie"
        for sample in method_comparisons
    )

    dnbr_mae = dnbr_global[
        "burned_area_mae_ha"
    ]

    if dnbr_mae > 0:

        area_mae_reduction = (
            (
                dnbr_mae
                - ai_global["burned_area_mae_ha"]
            )
            / dnbr_mae * 100
        )

    else:

        area_mae_reduction = None

    return {
        "sample_count": len(demo_ids),

        "regional_comparison": regional_comparison,

        "method_comparisons": method_comparisons,

        "global_method_comparison": {
            "ai": ai_global,

            "dnbr": dnbr_global,

            "f1_improvement_percentage_points": round(
                (
                    ai_global["global_f1"]
                    - dnbr_global["global_f1"]
                ) * 100, 4
            ),

            "iou_improvement_percentage_points": round(
                (
                    ai_global["global_iou"]
                    - dnbr_global["global_iou"]
                ) * 100, 4
            ),

            "area_mae_reduction_percentage": (
                round(area_mae_reduction, 4)
                if area_mae_reduction is not None
                else None
            ),

            "ai_wins_by_f1": ai_wins,

            "dnbr_wins_by_f1": dnbr_wins,

            "ties_by_f1": ties
        },

        "analysis_seconds": round(
            time.perf_counter() - start_time, 6
        ),

        "evaluation_scope": (
            "Five spatially separated test patches "
            "from the CaBuAr dataset. "
            "The results are not a general benchmark "
            "for all wildfire events."
        )
    }


def print_ranking(title, ranking):

    print(f"\n{title}")

    if not ranking:

        print("No applicable samples.")

        return

    for sample in ranking:

        print(
            f"{sample['rank']}. "
            f"{sample['display_name']}: "
            f"{sample['value']:.4f}"
        )


def main():

    print("Wildfire Comparison Tools Test")

    print("\nIndividual Method Comparison")

    result = compare_detection_methods(
        "wildfire_01"
    )

    print("Wildfire:", result["display_name"])

    print(
        "AI F1:",
        f"{result['ai']['f1']:.4f}"
    )

    print(
        "dNBR F1:",
        f"{result['dnbr']['f1']:.4f}"
    )

    print(
        "Better method by F1:",
        result["preferred_method_by_f1"]
    )

    print("Status: PASSED")

    print("\nTwo-Wildfire Comparison")

    pair = compare_wildfires([
        "wildfire_01",
        "wildfire_05"
    ])

    for sample in pair["samples"]:

        print(
            sample["display_name"],
            "| AI burned area:",
            f"{sample['ai_burned_area_ha']:.2f} ha",
            "| Burned NDVI change:",
            f"{sample['burned_mean_ndvi_change']:.4f}"
        )

    print("Status: PASSED")

    print("\nAll-Wildfire Comparison")

    result = compare_all_wildfires()

    regional = result["regional_comparison"]

    global_comparison = result[
        "global_method_comparison"
    ]

    ai = global_comparison["ai"]

    dnbr = global_comparison["dnbr"]

    print("Sample count:", result["sample_count"])

    print("\nGlobal Performance")

    print(
        "AI Global Precision:",
        f"{ai['global_precision']:.4f}"
    )

    print(
        "AI Global Recall:",
        f"{ai['global_recall']:.4f}"
    )

    print(
        "AI Global F1:",
        f"{ai['global_f1']:.4f}"
    )

    print(
        "AI Global IoU:",
        f"{ai['global_iou']:.4f}"
    )

    print(
        "AI Global FPR:",
        f"{ai['global_fpr']:.4f}"
    )

    print(
        "dNBR Global F1:",
        f"{dnbr['global_f1']:.4f}"
    )

    print(
        "dNBR Global IoU:",
        f"{dnbr['global_iou']:.4f}"
    )

    print(
        "dNBR Global FPR:",
        f"{dnbr['global_fpr']:.4f}"
    )

    print(
        "AI Macro F1:",
        f"{ai['macro_f1']:.4f}"
    )

    print(
        "dNBR Macro F1:",
        f"{dnbr['macro_f1']:.4f}"
    )

    print(
        "AI Area MAE:",
        f"{ai['burned_area_mae_ha']:.2f} ha"
    )

    print(
        "dNBR Area MAE:",
        f"{dnbr['burned_area_mae_ha']:.2f} ha"
    )

    print(
        "F1 improvement:",
        f"{global_comparison['f1_improvement_percentage_points']:.2f}",
        "percentage points"
    )

    print(
        "Area MAE reduction:",
        f"{global_comparison['area_mae_reduction_percentage']:.2f}%"
    )

    print(
        "AI wins by F1:",
        global_comparison["ai_wins_by_f1"]
    )

    print(
        "dNBR wins by F1:",
        global_comparison["dnbr_wins_by_f1"]
    )

    print(
        "Ties:",
        global_comparison["ties_by_f1"]
    )

    print_ranking(
        "Ranking by AI Burned Area (ha)",
        regional["rankings"]["ai_burned_area"]
    )

    print_ranking(
        "Ranking by dNBR Burned Area (ha)",
        regional["rankings"]["dnbr_burned_area"]
    )

    print_ranking(
        "Ranking by Largest Burned Region NDVI Decrease",
        regional["rankings"][
            "largest_burned_region_ndvi_decrease"
        ]
    )

    print("\nCombined Statistics")

    for key, value in regional[
        "combined_statistics"
    ].items():

        print(f"{key}: {value:.2f}")

    print(
        "\nTotal comparison time:",
        f"{result['analysis_seconds']:.4f}s"
    )

    print("\nAll comparison tests completed successfully.")

    print("Comparison tools verification: PASSED")

    print("No precomputed analysis results used.")


if __name__ == "__main__":
    main()
