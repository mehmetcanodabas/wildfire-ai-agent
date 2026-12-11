from pathlib import Path
import time
import json

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

import torch

from decoder import WildfireDecoder


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "data" / "processed" / "training_dataset.csv"
EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"
HDF5_PATH = ROOT_DIR / "data" / "raw" / "512x512.hdf5"
MODEL_PATH = ROOT_DIR / "models" / "wildfire_decoder.pt"
OUTPUT_DIR = ROOT_DIR / "results" / "decoder_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

AI_THRESHOLD = 0.50
PIXEL_AREA_HA = 0.04
NUM_THREADS = 2

SPLITS = ["train", "validation", "test"]

EXPECTED_COUNTS = {
    "train": 142,
    "validation": 6,
    "test": 5
}

DNBR_THRESHOLDS = np.round(
    np.arange(0.05, 0.501, 0.01), 2
)

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)


def calculate_nbr(image):

    nir = image[:, :, 7].astype(np.float32)
    swir = image[:, :, 11].astype(np.float32)

    denominator = nir + swir

    return np.divide(
        nir - swir,
        denominator,
        out=np.full_like(nir, np.nan),
        where=denominator != 0
    )


def calculate_dnbr(pre_fire, post_fire):

    dnbr = calculate_nbr(pre_fire) - calculate_nbr(post_fire)

    valid = (
        np.isfinite(dnbr)
        & np.any(pre_fire != 0, axis=-1)
        & np.any(post_fire != 0, axis=-1)
    )

    return dnbr, valid


def create_rgb(image):

    rgb = image[:, :, [3, 2, 1]].astype(np.float32)

    return np.clip(rgb / 3000.0, 0, 1)


def metrics_from_counts(tp, fp, fn, tn):

    eps = 1e-8

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    fpr = fp / (fp + tn + eps)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


def calculate_metrics(prediction, target, valid):

    prediction = prediction.astype(bool)
    target = target.astype(bool)
    valid = valid.astype(bool)

    assert prediction.shape == target.shape
    assert valid.shape == target.shape

    if not valid.any():
        raise ValueError("No valid pixels available.")

    tp = int((prediction & target & valid).sum())
    fp = int((prediction & ~target & valid).sum())
    fn = int((~prediction & target & valid).sum())
    tn = int((~prediction & ~target & valid).sum())

    return metrics_from_counts(tp, fp, fn, tn)


def aggregate_metrics(df, prefix):

    return metrics_from_counts(
        int(df[f"{prefix}_tp"].sum()),
        int(df[f"{prefix}_fp"].sum()),
        int(df[f"{prefix}_fn"].sum()),
        int(df[f"{prefix}_tn"].sum())
    )


def create_error_map(prediction, target, valid):

    error = np.zeros(target.shape, dtype=np.uint8)

    error[prediction & ~target] = 1
    error[~prediction & target] = 2
    error[prediction & target] = 3
    error[~valid] = 4

    return error


ERROR_COLORS = [
    "#202020",
    "#e53935",
    "#2196f3",
    "#4caf50",
    "#bdbdbd"
]

error_cmap = ListedColormap(ERROR_COLORS)

error_norm = BoundaryNorm(
    [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
    error_cmap.N
)

legend_elements = [
    Patch(facecolor=ERROR_COLORS[0], label="True Negative"),
    Patch(facecolor=ERROR_COLORS[1], label="False Positive"),
    Patch(facecolor=ERROR_COLORS[2], label="False Negative"),
    Patch(facecolor=ERROR_COLORS[3], label="True Positive"),
    Patch(facecolor=ERROR_COLORS[4], label="Invalid Pixel")
]


def load_model():

    model = WildfireDecoder().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict(model, features):

    with torch.inference_mode():

        logits = model(features.to(DEVICE))

        probabilities = (
            torch.sigmoid(logits)
            .squeeze()
            .cpu()
            .numpy()
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid AI probabilities.")

    prediction = probabilities >= AI_THRESHOLD

    return probabilities, prediction


def load_raw_sample(hdf, sample_id):

    group = hdf[sample_id]

    pre_fire = group["pre_fire"][:]
    post_fire = group["post_fire"][:]
    target = group["mask"][:].squeeze()

    assert pre_fire.shape == (512, 512, 12)
    assert post_fire.shape == (512, 512, 12)
    assert target.shape == (512, 512)
    assert np.isin(target, [0, 1]).all()

    return pre_fire, post_fire, target.astype(bool)


def save_figure(fig, filename):

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def optimize_dnbr_threshold(dataset, hdf):

    validation_dataset = dataset.loc[
        dataset["split"] == "validation"
    ]

    validation_samples = []

    for row in validation_dataset.itertuples(index=False):

        pre_fire, post_fire, target = load_raw_sample(
            hdf, row.sample_id
        )

        dnbr, valid = calculate_dnbr(pre_fire, post_fire)

        validation_samples.append(
            (dnbr, target, valid)
        )

    records = []

    for threshold in DNBR_THRESHOLDS:

        tp = fp = fn = tn = 0

        for dnbr, target, valid in validation_samples:

            prediction = dnbr >= threshold

            metrics = calculate_metrics(
                prediction, target, valid
            )

            tp += metrics["tp"]
            fp += metrics["fp"]
            fn += metrics["fn"]
            tn += metrics["tn"]

        global_metrics = metrics_from_counts(tp, fp, fn, tn)

        records.append({
            "threshold": float(threshold),
            **global_metrics
        })

    threshold_df = pd.DataFrame(records)

    threshold_df.to_csv(
        OUTPUT_DIR / "dnbr_threshold_validation.csv",
        index=False
    )

    best_row = threshold_df.loc[
        threshold_df["iou"].idxmax()
    ]

    best_threshold = float(best_row["threshold"])

    print("\ndNBR Threshold Optimization")
    print("Validation samples:", len(validation_samples))
    print("Best dNBR threshold:", f"{best_threshold:.2f}")
    print("Validation dNBR F1:", f"{best_row['f1']:.4f}")
    print("Validation dNBR IoU:", f"{best_row['iou']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        threshold_df["threshold"],
        threshold_df["f1"],
        label="Validation F1"
    )

    ax.plot(
        threshold_df["threshold"],
        threshold_df["iou"],
        label="Validation IoU"
    )

    ax.axvline(
        best_threshold,
        linestyle="--",
        color="gray",
        label=f"Selected threshold: {best_threshold:.2f}"
    )

    ax.set_xlabel("dNBR Threshold")
    ax.set_ylabel("Score")
    ax.set_title("dNBR Threshold Selection on Validation")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    save_figure(fig, "dnbr_threshold_optimization.png")

    return best_threshold


def visualize_sample(
    sample_id,
    split,
    sample_number,
    pre_fire,
    post_fire,
    target,
    valid,
    ai_probability,
    ai_prediction,
    dnbr,
    dnbr_prediction,
    ai_metrics,
    dnbr_metrics,
    dnbr_threshold
):

    fig, axes = plt.subplots(3, 3, figsize=(14, 14))

    gt_area = (target & valid).sum() * PIXEL_AREA_HA
    ai_area = (ai_prediction & valid).sum() * PIXEL_AREA_HA
    dnbr_area = (dnbr_prediction & valid).sum() * PIXEL_AREA_HA

    axes[0, 0].imshow(create_rgb(pre_fire))
    axes[0, 0].set_title("Pre-fire RGB")

    axes[0, 1].imshow(create_rgb(post_fire))
    axes[0, 1].set_title("Post-fire RGB")

    axes[0, 2].imshow(
        np.ma.masked_where(~valid, target),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title(
        f"Ground Truth | {gt_area:.1f} ha"
    )

    probability_image = axes[1, 0].imshow(
        np.ma.masked_where(~valid, ai_probability),
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title("TerraMind AI Probability")

    fig.colorbar(
        probability_image,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04
    )

    axes[1, 1].imshow(
        np.ma.masked_where(~valid, ai_prediction),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title(
        f"AI Prediction | {ai_area:.1f} ha\n"
        f"F1={ai_metrics['f1']:.3f} | "
        f"IoU={ai_metrics['iou']:.3f}"
    )

    axes[1, 2].imshow(
        create_error_map(ai_prediction, target, valid),
        cmap=error_cmap,
        norm=error_norm
    )

    axes[1, 2].set_title("AI Error Map")

    dnbr_image = axes[2, 0].imshow(
        np.ma.masked_where(~valid, dnbr),
        cmap="RdYlGn_r",
        vmin=-0.5,
        vmax=0.8
    )

    axes[2, 0].set_title(
        f"dNBR | Threshold={dnbr_threshold:.2f}"
    )

    fig.colorbar(
        dnbr_image,
        ax=axes[2, 0],
        fraction=0.046,
        pad=0.04
    )

    axes[2, 1].imshow(
        np.ma.masked_where(~valid, dnbr_prediction),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[2, 1].set_title(
        f"dNBR Prediction | {dnbr_area:.1f} ha\n"
        f"F1={dnbr_metrics['f1']:.3f} | "
        f"IoU={dnbr_metrics['iou']:.3f}"
    )

    axes[2, 2].imshow(
        create_error_map(dnbr_prediction, target, valid),
        cmap=error_cmap,
        norm=error_norm
    )

    axes[2, 2].set_title("dNBR Error Map")

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"{split.upper()} Sample {sample_number:02d}\n"
        f"{sample_id}",
        fontsize=14
    )

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=5
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])

    save_figure(
        fig,
        f"{split}_sample_{sample_number:02d}.png"
    )


def print_metrics(metrics):

    for key in ["precision", "recall", "f1", "iou", "fpr"]:
        print(f"{key.upper():10s}: {metrics[key]:.4f}")


def save_comparison_charts(summary_df, test_df):

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    positions = np.arange(len(SPLITS))
    width = 0.35

    for ax, metric in zip(axes, ["f1", "iou"]):

        for offset, method in [
            (-width / 2, "TerraMind AI"),
            (width / 2, "dNBR")
        ]:

            values = (
                summary_df.loc[summary_df["method"] == method]
                .set_index("split")
                .reindex(SPLITS)[metric]
            )

            bars = ax.bar(
                positions + offset,
                values,
                width,
                label=method
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                padding=3,
                fontsize=9
            )

        ax.set_xticks(
            positions,
            ["Training", "Validation", "Test"]
        )

        ax.set_ylim(0, 1.10)
        ax.set_title(f"Global {metric.upper()} Comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    save_figure(fig, "global_performance_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    positions = np.arange(len(test_df))

    labels = [
        f"Test {number}"
        for number in test_df["sample_number"]
    ]

    for ax, metric in zip(axes, ["f1", "recall"]):

        for offset, prefix, name in [
            (-width / 2, "ai", "TerraMind AI"),
            (width / 2, "dnbr", "dNBR")
        ]:

            bars = ax.bar(
                positions + offset,
                test_df[f"{prefix}_{metric}"],
                width,
                label=name
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                padding=3,
                fontsize=9
            )

        ax.set_xticks(positions, labels)
        ax.set_ylim(0, 1.10)
        ax.set_title(f"Individual Test {metric.upper()}")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    save_figure(fig, "individual_test_comparison.png")

    fig, ax = plt.subplots(figsize=(12, 6))

    width = 0.25

    for offset, column, label in [
        (-width, "ground_truth_area_ha", "Ground Truth"),
        (0, "ai_area_ha", "TerraMind AI"),
        (width, "dnbr_area_ha", "dNBR")
    ]:

        ax.bar(
            positions + offset,
            test_df[column],
            width,
            label=label
        )

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Burned Area (ha)")
    ax.set_title("Test Burned Area Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    save_figure(fig, "burned_area_comparison.png")


def main():

    start_time = time.time()

    dataset = pd.read_csv(DATASET_PATH)

    assert len(dataset) == 153
    assert dataset["sample_id"].is_unique

    for split, expected_count in EXPECTED_COUNTS.items():
        assert dataset["split"].eq(split).sum() == expected_count

    assert dataset.groupby("uuid")["split"].nunique().max() == 1

    assert (
        dataset.groupby("spatial_group")["split"]
        .nunique().max() == 1
    )

    dataset = (
        dataset.sort_values("sample_id")
        .reset_index(drop=True)
    )

    print("Device:", DEVICE)
    print("Total samples:", len(dataset))
    print("AI threshold:", AI_THRESHOLD)

    print("\nLoading best model...")

    model = load_model()

    print("Model loaded successfully.")

    records = []

    with h5py.File(HDF5_PATH, "r") as hdf:

        dnbr_threshold = optimize_dnbr_threshold(dataset, hdf)

        print("\nThresholds fixed.")
        print("AI threshold:", AI_THRESHOLD)
        print("dNBR threshold:", dnbr_threshold)

        print("\nEvaluating all samples...\n")

        for split in SPLITS:

            subset = dataset.loc[dataset["split"] == split]

            for sample_number, row in enumerate(
                subset.itertuples(index=False),
                start=1
            ):

                sample_id = row.sample_id

                embedding_path = (
                    EMBEDDINGS_DIR / split / f"{sample_id}.pt"
                )

                sample = torch.load(
                    embedding_path,
                    map_location="cpu",
                    weights_only=True
                )

                assert sample["sample_id"] == sample_id
                assert sample["uuid"] == row.uuid
                assert sample["split"] == split

                features = (
                    sample["features"]
                    .float()
                    .unsqueeze(0)
                    .contiguous()
                )

                assert features.shape == (1, 1536, 32, 32)

                pre_fire, post_fire, target = load_raw_sample(
                    hdf, sample_id
                )

                cached_target = sample["mask"].numpy().astype(bool)

                assert np.array_equal(target, cached_target)

                dnbr, valid = calculate_dnbr(
                    pre_fire, post_fire
                )

                dnbr_prediction = dnbr >= dnbr_threshold

                inference_start = time.perf_counter()

                ai_probability, ai_prediction = predict(
                    model, features
                )

                inference_time = (
                    time.perf_counter() - inference_start
                )

                ai_metrics = calculate_metrics(
                    ai_prediction, target, valid
                )

                dnbr_metrics = calculate_metrics(
                    dnbr_prediction, target, valid
                )

                ai_full_metrics = calculate_metrics(
                    ai_prediction,
                    target,
                    np.ones_like(target, dtype=bool)
                )

                gt_area = (target & valid).sum() * PIXEL_AREA_HA

                ai_area = (
                    (ai_prediction & valid).sum() * PIXEL_AREA_HA
                )

                dnbr_area = (
                    (dnbr_prediction & valid).sum() * PIXEL_AREA_HA
                )

                record = {
                    "sample_number": sample_number,
                    "sample_id": sample_id,
                    "uuid": row.uuid,
                    "spatial_group": row.spatial_group,
                    "split": split,
                    "burned_ratio": row.burned_ratio,
                    "valid_pixel_ratio": valid.mean(),
                    "ground_truth_area_ha": gt_area,
                    "ai_area_ha": ai_area,
                    "dnbr_area_ha": dnbr_area,
                    "ai_area_error_ha": ai_area - gt_area,
                    "dnbr_area_error_ha": dnbr_area - gt_area,
                    "ai_absolute_area_error_ha": abs(ai_area - gt_area),
                    "dnbr_absolute_area_error_ha": abs(dnbr_area - gt_area),
                    "f1_difference": ai_metrics["f1"] - dnbr_metrics["f1"],
                    "decoder_inference_seconds": inference_time
                }

                for prefix, metrics in [
                    ("ai", ai_metrics),
                    ("dnbr", dnbr_metrics),
                    ("ai_full", ai_full_metrics)
                ]:

                    record.update({
                        f"{prefix}_{key}": value
                        for key, value in metrics.items()
                    })

                records.append(record)

                print(
                    f"{split:10s} | "
                    f"Sample {sample_number:03d} | "
                    f"Burned={row.burned_ratio * 100:6.2f}% | "
                    f"AI F1={ai_metrics['f1']:.4f} | "
                    f"dNBR F1={dnbr_metrics['f1']:.4f} | "
                    f"AI R={ai_metrics['recall']:.4f}",
                    flush=True
                )

                if split in ["validation", "test"]:

                    visualize_sample(
                        sample_id=sample_id,
                        split=split,
                        sample_number=sample_number,
                        pre_fire=pre_fire,
                        post_fire=post_fire,
                        target=target,
                        valid=valid,
                        ai_probability=ai_probability,
                        ai_prediction=ai_prediction,
                        dnbr=dnbr,
                        dnbr_prediction=dnbr_prediction,
                        ai_metrics=ai_metrics,
                        dnbr_metrics=dnbr_metrics,
                        dnbr_threshold=dnbr_threshold
                    )

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        OUTPUT_DIR / "all_sample_metrics.csv",
        index=False
    )

    summary_records = []

    print("\nGlobal Evaluation Results")

    for split in SPLITS:

        subset = results_df.loc[results_df["split"] == split]

        print(f"\n{split.upper()}")
        print("Samples:", len(subset))
        print("Spatial groups:", subset["spatial_group"].nunique())

        for prefix, method in [
            ("ai", "TerraMind AI"),
            ("dnbr", "dNBR")
        ]:

            global_metrics = aggregate_metrics(subset, prefix)

            macro_metrics = {
                f"macro_{key}": subset[f"{prefix}_{key}"].mean()
                for key in ["precision", "recall", "f1", "iou"]
            }

            area_mae = subset[
                f"{prefix}_absolute_area_error_ha"
            ].mean()

            print(f"\n{method}")

            print_metrics(global_metrics)

            print("Macro F1:", f"{macro_metrics['macro_f1']:.4f}")
            print("Macro IoU:", f"{macro_metrics['macro_iou']:.4f}")
            print("Burned area MAE:", f"{area_mae:.2f} ha")

            summary_records.append({
                "split": split,
                "method": method,
                "sample_count": len(subset),
                "spatial_group_count": subset["spatial_group"].nunique(),
                **global_metrics,
                **macro_metrics,
                "burned_area_mae_ha": area_mae
            })

    summary_df = pd.DataFrame(summary_records)

    summary_df.to_csv(
        OUTPUT_DIR / "global_summary.csv",
        index=False
    )

    print("\nAI Evaluation - All Pixels")

    for split in SPLITS:

        subset = results_df.loc[results_df["split"] == split]

        metrics = aggregate_metrics(subset, "ai_full")

        print(f"\n{split.upper()}")

        print_metrics(metrics)

    test_df = results_df.loc[
        results_df["split"] == "test"
    ].copy()

    validation_df = results_df.loc[
        results_df["split"] == "validation"
    ].copy()

    test_df.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False
    )

    print("\nIndividual Validation Results\n")

    print(
        validation_df[[
            "sample_number",
            "burned_ratio",
            "ai_precision",
            "ai_recall",
            "ai_f1",
            "ai_iou",
            "dnbr_f1"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nIndividual Test Results\n")

    print(
        test_df[[
            "sample_number",
            "burned_ratio",
            "ai_precision",
            "ai_recall",
            "ai_f1",
            "ai_iou",
            "dnbr_f1",
            "dnbr_iou",
            "f1_difference"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nTest Burned Area Comparison (ha)\n")

    print(
        test_df[[
            "sample_number",
            "ground_truth_area_ha",
            "ai_area_ha",
            "dnbr_area_ha",
            "ai_area_error_ha",
            "dnbr_area_error_ha"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nTest Decoder Inference Time")

    print(
        "Mean:",
        f"{test_df['decoder_inference_seconds'].mean():.4f}s"
    )

    save_comparison_charts(summary_df, test_df)

    elapsed_time = time.time() - start_time

    config = {
        "model_path": MODEL_PATH.relative_to(ROOT_DIR).as_posix(),
        "ai_threshold": AI_THRESHOLD,
        "dnbr_threshold": dnbr_threshold,
        "dnbr_threshold_selection": "Maximum global validation IoU",
        "dnbr_threshold_grid": DNBR_THRESHOLDS.tolist(),
        "pixel_area_ha": PIXEL_AREA_HA,
        "device": str(DEVICE),
        "cpu_threads": NUM_THREADS,
        "sample_counts": EXPECTED_COUNTS,
        "evaluation_seconds": elapsed_time
    }

    with open(
        OUTPUT_DIR / "evaluation_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=4)

    final_ai = aggregate_metrics(test_df, "ai")
    final_dnbr = aggregate_metrics(test_df, "dnbr")

    print("\nFinal Test Summary")
    print("TerraMind AI F1:", f"{final_ai['f1']:.4f}")
    print("TerraMind AI IoU:", f"{final_ai['iou']:.4f}")
    print("dNBR F1:", f"{final_dnbr['f1']:.4f}")
    print("dNBR IoU:", f"{final_dnbr['iou']:.4f}")

    print(
        "F1 difference:",
        f"{final_ai['f1'] - final_dnbr['f1']:+.4f}"
    )

    print("\nEvaluation time:", f"{elapsed_time:.2f} seconds")
    print("Results saved to:", OUTPUT_DIR)
    print("\nDecoder evaluation completed.")


if __name__ == "__main__":
    main()