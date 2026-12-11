from io import BytesIO

import numpy as np

from PIL import Image

from matplotlib import colormaps

from rasterio.transform import (
    from_bounds,
    array_bounds
)

from rasterio.warp import (
    calculate_default_transform,
    reproject,
    transform_bounds,
    Resampling
)

from backend.data_loader import (
    load_images,
    load_metadata,
    load_ground_truth
)

from backend.segmentation import run_segmentation

from backend.dnbr import run_dnbr

from backend.ndvi import run_ndvi


TARGET_CRS = "EPSG:3857"

RGB_BANDS = [3, 2, 1]

RGB_SCALE = 3000.0

MASK_ALPHA = 190

OVERLAY_ALPHA = 115


LAYER_CATALOG = {
    "pre_fire": {
        "name": "Pre-fire RGB",
        "type": "imagery"
    },
    "post_fire": {
        "name": "Post-fire RGB",
        "type": "imagery"
    },
    "ai_mask": {
        "name": "AI Burned Area",
        "type": "mask",
        "color": "#EF4444"
    },
    "ground_truth": {
        "name": "Ground Truth",
        "type": "mask",
        "color": "#22C55E"
    },
    "dnbr": {
        "name": "dNBR",
        "type": "continuous",
        "minimum": -0.5,
        "maximum": 1.0,
        "colormap": "RdYlGn_r"
    },
    "dnbr_mask": {
        "name": "dNBR Burned Area",
        "type": "mask",
        "color": "#F97316"
    },
    "ndvi_pre": {
        "name": "Pre-fire NDVI",
        "type": "continuous",
        "minimum": -1.0,
        "maximum": 1.0,
        "colormap": "BrBG"
    },
    "ndvi_post": {
        "name": "Post-fire NDVI",
        "type": "continuous",
        "minimum": -1.0,
        "maximum": 1.0,
        "colormap": "BrBG"
    },
    "ndvi_change": {
        "name": "NDVI Change",
        "type": "continuous",
        "minimum": -1.0,
        "maximum": 1.0,
        "colormap": "RdYlGn"
    },
    "ai_overlay": {
        "name": "AI Burned Area Overlay",
        "type": "overlay",
        "color": "#EF4444",
        "opacity": OVERLAY_ALPHA / 255,
        "base_layer": "post_fire"
    },
    "ground_truth_overlay": {
        "name": "Ground Truth Overlay",
        "type": "overlay",
        "color": "#22C55E",
        "opacity": OVERLAY_ALPHA / 255,
        "base_layer": "post_fire"
    },
    "dnbr_overlay": {
        "name": "dNBR Burned Area Overlay",
        "type": "overlay",
        "color": "#F97316",
        "opacity": OVERLAY_ALPHA / 255,
        "base_layer": "post_fire"
    }
}


def list_layers():

    return [
        {
            "layer_id": layer_id,
            **layer
        }

        for layer_id, layer
        in LAYER_CATALOG.items()
    ]


def hex_to_rgb(color):

    color = color.lstrip("#")

    return tuple(
        int(color[index:index + 2], 16)

        for index in (0, 2, 4)
    )


def create_rgb_image(image):

    rgb = image[:, :, RGB_BANDS].astype(
        np.float32
    )

    rgb = np.clip(
        rgb / RGB_SCALE,
        0.0,
        1.0
    )

    rgb = (
        rgb * 255
    ).astype(np.uint8)

    alpha = np.where(
        np.any(image != 0, axis=-1),
        255,
        0
    ).astype(np.uint8)

    return np.dstack([
        rgb,
        alpha
    ])


def create_mask_image(
    mask,
    color,
    valid_mask=None,
    alpha=MASK_ALPHA
):

    mask = np.squeeze(
        np.asarray(mask)
    ).astype(bool)

    if valid_mask is not None:

        mask = (
            mask
            & np.asarray(valid_mask).astype(bool)
        )

    rgba = np.zeros(
        (*mask.shape, 4),
        dtype=np.uint8
    )

    rgba[mask, :3] = hex_to_rgb(color)

    rgba[mask, 3] = alpha

    return rgba


def create_overlay_image(
    image,
    mask,
    color,
    valid_mask=None
):

    base_rgba = create_rgb_image(image)

    image_valid_mask = (
        base_rgba[:, :, 3] > 0
    )

    if valid_mask is not None:

        overlay_valid_mask = (
            image_valid_mask
            & np.asarray(valid_mask).astype(bool)
        )

    else:

        overlay_valid_mask = image_valid_mask

    mask_rgba = create_mask_image(
        mask=mask,
        color=color,
        valid_mask=overlay_valid_mask,
        alpha=OVERLAY_ALPHA
    )

    base_image = Image.fromarray(
        base_rgba
    )

    mask_image = Image.fromarray(
        mask_rgba
    )

    overlay = Image.alpha_composite(
        base_image,
        mask_image
    )

    return np.array(
        overlay,
        dtype=np.uint8
    )


def create_continuous_image(
    values,
    minimum,
    maximum,
    colormap,
    valid_mask=None
):

    values = np.asarray(
        values,
        dtype=np.float32
    )

    valid = np.isfinite(values)

    if valid_mask is not None:

        valid &= np.asarray(
            valid_mask
        ).astype(bool)

    safe_values = np.where(
        valid,
        values,
        minimum
    )

    normalized = np.clip(
        (
            safe_values - minimum
        ) / (
            maximum - minimum
        ),
        0.0,
        1.0
    )

    color_function = colormaps[colormap]

    rgba = (
        color_function(normalized) * 255
    ).astype(np.uint8)

    rgba[~valid] = 0

    return rgba


def unpack_bounds(bounds):

    if isinstance(bounds, (list, tuple)):

        if len(bounds) != 4:

            raise ValueError(
                "Invalid projected bounds."
            )

        return tuple(
            float(value)
            for value in bounds
        )

    possible_keys = [
        ("left", "bottom", "right", "top"),
        ("min_x", "min_y", "max_x", "max_y"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("x_min", "y_min", "x_max", "y_max"),
        ("west", "south", "east", "north"),
        ("minx", "miny", "maxx", "maxy")
    ]

    for keys in possible_keys:

        if all(key in bounds for key in keys):

            return tuple(
                float(bounds[key])
                for key in keys
            )

    raise ValueError(
        f"Unsupported projected bounds: {bounds}"
    )


def get_coordinate_direction(coordinates):

    if isinstance(coordinates, (list, tuple)):

        if len(coordinates) >= 2:

            return float(
                coordinates[-1]
            ) - float(
                coordinates[0]
            )

    if isinstance(coordinates, dict):

        for first_key, last_key in [
            ("first", "last"),
            ("start", "end"),
            ("first_value", "last_value")
        ]:

            if (
                first_key in coordinates
                and last_key in coordinates
            ):

                return float(
                    coordinates[last_key]
                ) - float(
                    coordinates[first_key]
                )

        for step_key in [
            "step",
            "spacing",
            "resolution"
        ]:

            if step_key in coordinates:

                step = float(
                    coordinates[step_key]
                )

                if step != 0:

                    return step

    return None


def orient_raster(rgba, geography):

    x_direction = get_coordinate_direction(
        geography.get("x_coordinates")
    )

    y_direction = get_coordinate_direction(
        geography.get("y_coordinates")
    )

    if x_direction is not None:

        if x_direction < 0:

            rgba = np.flip(
                rgba,
                axis=1
            )

    if y_direction is not None:

        if y_direction > 0:

            rgba = np.flip(
                rgba,
                axis=0
            )

    return np.ascontiguousarray(rgba)


def reproject_image(rgba, geography):

    rgba = orient_raster(
        rgba,
        geography
    )

    source_crs = geography["source_crs"]

    left, bottom, right, top = unpack_bounds(
        geography["projected_bounds"]
    )

    source_height, source_width = rgba.shape[:2]

    source_transform = from_bounds(
        left,
        bottom,
        right,
        top,
        source_width,
        source_height
    )

    (
        destination_transform,
        destination_width,
        destination_height
    ) = calculate_default_transform(
        source_crs,
        TARGET_CRS,
        source_width,
        source_height,
        left,
        bottom,
        right,
        top
    )

    destination = np.zeros(
        (
            4,
            destination_height,
            destination_width
        ),
        dtype=np.uint8
    )

    source = np.moveaxis(
        rgba,
        -1,
        0
    )

    reproject(
        source=source,
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=destination_transform,
        dst_crs=TARGET_CRS,
        src_alpha=4,
        dst_alpha=4,
        resampling=Resampling.nearest
    )

    destination = np.moveaxis(
        destination,
        0,
        -1
    )

    projected_bounds = array_bounds(
        destination_height,
        destination_width,
        destination_transform
    )

    west, south, east, north = transform_bounds(
        TARGET_CRS,
        "EPSG:4326",
        *projected_bounds
    )

    leaflet_bounds = [
        [float(south), float(west)],
        [float(north), float(east)]
    ]

    return destination, leaflet_bounds


def generate_layer(wildfire_id, layer_id):

    if layer_id not in LAYER_CATALOG:

        raise ValueError(
            f"Unknown layer: {layer_id}"
        )

    layer = LAYER_CATALOG[layer_id]

    metadata = load_metadata(wildfire_id)

    geography = metadata[
        "post_fire_geography"
    ]

    if layer_id in {
        "pre_fire",
        "post_fire"
    }:

        pre_fire, post_fire = load_images(
            wildfire_id
        )

        if layer_id == "pre_fire":

            rgba = create_rgb_image(
                pre_fire
            )

            geography = metadata[
                "pre_fire_geography"
            ]

        else:

            rgba = create_rgb_image(
                post_fire
            )

    elif layer_id in {
        "ai_mask",
        "ai_overlay"
    }:

        result = run_segmentation(
            wildfire_id
        )

        if layer_id == "ai_mask":

            rgba = create_mask_image(
                result["burned_mask"],
                layer["color"],
                result["valid_mask"]
            )

        else:

            _, post_fire = load_images(
                wildfire_id
            )

            rgba = create_overlay_image(
                post_fire,
                result["burned_mask"],
                layer["color"],
                result["valid_mask"]
            )

    elif layer_id in {
        "ground_truth",
        "ground_truth_overlay"
    }:

        mask = load_ground_truth(
            wildfire_id
        )

        if layer_id == "ground_truth":

            rgba = create_mask_image(
                mask,
                layer["color"]
            )

        else:

            _, post_fire = load_images(
                wildfire_id
            )

            rgba = create_overlay_image(
                post_fire,
                mask,
                layer["color"]
            )

    elif layer_id in {
        "dnbr",
        "dnbr_mask",
        "dnbr_overlay"
    }:

        result = run_dnbr(
            wildfire_id
        )

        if layer_id == "dnbr_mask":

            rgba = create_mask_image(
                result["burned_mask"],
                layer["color"],
                result["valid_mask"]
            )

        elif layer_id == "dnbr_overlay":

            _, post_fire = load_images(
                wildfire_id
            )

            rgba = create_overlay_image(
                post_fire,
                result["burned_mask"],
                layer["color"],
                result["valid_mask"]
            )

        else:

            rgba = create_continuous_image(
                result["dnbr"],
                layer["minimum"],
                layer["maximum"],
                layer["colormap"],
                result["valid_mask"]
            )

    elif layer_id in {
        "ndvi_pre",
        "ndvi_post",
        "ndvi_change"
    }:

        result = run_ndvi(
            wildfire_id
        )

        rgba = create_continuous_image(
            result[layer_id],
            layer["minimum"],
            layer["maximum"],
            layer["colormap"],
            result["valid_mask"]
        )

        if layer_id == "ndvi_pre":

            geography = metadata[
                "pre_fire_geography"
            ]

    else:

        raise ValueError(
            f"Unsupported layer: {layer_id}"
        )

    projected_image, bounds = reproject_image(
        rgba,
        geography
    )

    return {
        "wildfire_id": wildfire_id,
        "layer_id": layer_id,
        "name": layer["name"],
        "rgba": projected_image,
        "bounds": bounds,
        "crs": TARGET_CRS,
        "width": projected_image.shape[1],
        "height": projected_image.shape[0]
    }


def encode_png(rgba):

    image = Image.fromarray(rgba)

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def get_layer_png(wildfire_id, layer_id):

    result = generate_layer(
        wildfire_id,
        layer_id
    )

    return encode_png(
        result["rgba"]
    )


def get_layer_metadata(wildfire_id, layer_id):

    result = generate_layer(
        wildfire_id,
        layer_id
    )

    return {
        "wildfire_id": wildfire_id,
        "layer_id": layer_id,
        "name": result["name"],
        "bounds": result["bounds"],
        "crs": result["crs"],
        "width": result["width"],
        "height": result["height"],
        **LAYER_CATALOG[layer_id]
    }


def main():

    import time

    from pathlib import Path

    root_dir = Path(
        __file__
    ).resolve().parents[1]

    output_dir = (
        root_dir
        / "results"
        / "visualization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Wildfire Visualization Test")

    print("Available layers:", len(LAYER_CATALOG))

    print("Target CRS:", TARGET_CRS)

    passed = 0

    overlay_passed = 0

    start_time = time.perf_counter()

    for index in range(1, 6):

        wildfire_id = f"wildfire_{index:02d}"

        print(f"\nWildfire: {wildfire_id}")

        generated_layers = {}

        for layer_id in LAYER_CATALOG:

            print(f"\nTesting: {layer_id}")

            layer_start = time.perf_counter()

            result = generate_layer(
                wildfire_id,
                layer_id
            )

            generated_layers[layer_id] = result

            rgba = result["rgba"]

            assert rgba.ndim == 3

            assert rgba.shape[2] == 4

            assert rgba.dtype == np.uint8

            assert result["crs"] == TARGET_CRS

            south, west = result["bounds"][0]

            north, east = result["bounds"][1]

            assert south < north

            assert west < east

            assert -90 <= south <= 90

            assert -90 <= north <= 90

            assert -180 <= west <= 180

            assert -180 <= east <= 180

            assert np.any(rgba[:, :, 3] > 0)

            png = encode_png(rgba)

            assert png.startswith(
                b"\x89PNG\r\n\x1a\n"
            )

            output_path = (
                output_dir
                / f"{wildfire_id}_{layer_id}.png"
            )

            output_path.write_bytes(png)

            print(
                "Image shape:",
                rgba.shape
            )

            print(
                "Leaflet bounds:",
                result["bounds"]
            )

            print(
                "Visible pixels:",
                np.count_nonzero(
                    rgba[:, :, 3]
                )
            )

            print(
                "PNG size:",
                f"{len(png) / 1024:.2f} KB"
            )

            print(
                "Generation time:",
                f"{time.perf_counter() - layer_start:.4f}s"
            )

            print(
                "Saved:",
                output_path.name
            )

            print("Status: PASSED")

            passed += 1

        print("\nOverlay Verification")

        post_fire = generated_layers["post_fire"]

        base_rgba = post_fire["rgba"]

        overlay_pairs = [
            ("ai_overlay", "ai_mask"),
            ("ground_truth_overlay", "ground_truth"),
            ("dnbr_overlay", "dnbr_mask")
        ]

        for overlay_id, mask_id in overlay_pairs:

            overlay = generated_layers[overlay_id]

            mask = generated_layers[mask_id]

            overlay_rgba = overlay["rgba"]

            mask_rgba = mask["rgba"]

            assert (
                overlay["bounds"]
                == post_fire["bounds"]
            )

            assert (
                mask["bounds"]
                == post_fire["bounds"]
            )

            assert (
                overlay_rgba.shape
                == base_rgba.shape
            )

            assert (
                mask_rgba.shape
                == base_rgba.shape
            )

            assert np.array_equal(
                overlay_rgba[:, :, 3],
                base_rgba[:, :, 3]
            )

            visible = base_rgba[:, :, 3] > 0

            burned = (
                mask_rgba[:, :, 3] > 0
            ) & visible

            unburned = (
                mask_rgba[:, :, 3] == 0
            ) & visible

            changed_pixels = np.any(
                overlay_rgba[:, :, :3]
                != base_rgba[:, :, :3],
                axis=-1
            )

            assert np.any(
                changed_pixels & burned
            )

            assert not np.any(
                changed_pixels & unburned
            )

            print(
                f"{overlay_id}: PASSED"
            )

            print(
                "Highlighted pixels:",
                np.count_nonzero(
                    changed_pixels & burned
                )
            )

            print(
                "Unburned pixels preserved:",
                np.count_nonzero(unburned)
            )

            overlay_passed += 1

    print("\nVisualization Test Summary")

    print(
        "Successful layers:",
        f"{passed}/{5 * len(LAYER_CATALOG)}"
    )

    print(
        "Successful overlay checks:",
        f"{overlay_passed}/15"
    )

    print(
        "Total generation time:",
        f"{time.perf_counter() - start_time:.4f}s"
    )

    print("Output directory:", output_dir)

    print("Visualization verification: PASSED")

    print("No LLM API calls performed.")


if __name__ == "__main__":
    main()