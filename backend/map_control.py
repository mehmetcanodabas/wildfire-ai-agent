import json

from typing import Literal

from langchain_core.tools import tool

from backend.tools import normalize_wildfire_id

from backend.visualization import LAYER_CATALOG


MapLayer = Literal[
    "pre_fire",
    "post_fire",
    "ai_mask",
    "ground_truth",
    "dnbr",
    "dnbr_mask",
    "ndvi_pre",
    "ndvi_post",
    "ndvi_change",
    "ai_overlay",
    "ground_truth_overlay",
    "dnbr_overlay"
]


DEFAULT_TOOL_LAYERS = {
    "get_wildfire_info": "post_fire",

    "reverse_geocode": "post_fire",

    "predict_burned_area": "ai_overlay",

    "evaluate_segmentation": "ai_overlay",

    "calculate_dnbr": "dnbr_overlay",

    "evaluate_dnbr": "dnbr_overlay",

    "calculate_ndvi": "ndvi_change",

    "analyze_burned_area_ndvi": "ndvi_change",

    "compare_detection_methods": "ai_overlay"
}


def create_map_action(
    wildfire_id: str,
    layer_id: str
):

    wildfire_id = normalize_wildfire_id(
        wildfire_id
    )

    if layer_id not in LAYER_CATALOG:

        raise ValueError(
            f"Unknown map layer: {layer_id}"
        )

    layer = LAYER_CATALOG[layer_id]

    base_url = (
        f"/api/wildfires/{wildfire_id}"
        f"/layers/{layer_id}"
    )

    return {
        "action": "show_layer",

        "wildfire_id": wildfire_id,

        "layer_id": layer_id,

        "layer_name": layer["name"],

        "metadata_url": (
            f"{base_url}/metadata"
        ),

        "image_url": (
            f"{base_url}/image"
        ),

        "fit_bounds": True
    }


@tool
def show_map_layer(
    wildfire_id: str,
    layer_id: MapLayer
) -> dict:
    """
    Request the application to display a selected map layer
    for one of the five available wildfire study regions.

    Supported layers:

    pre_fire: Pre-fire Sentinel-2 RGB imagery.

    post_fire: Post-fire Sentinel-2 RGB imagery.

    ai_mask: Transparent AI-predicted burned area mask.

    ground_truth: Transparent reference burned area mask.

    dnbr: Continuous dNBR spectral change map.

    dnbr_mask: Transparent dNBR burned area mask.

    ndvi_pre: Pre-fire NDVI map.

    ndvi_post: Post-fire NDVI map.

    ndvi_change: NDVI change map.

    ai_overlay: Post-fire RGB imagery with AI-predicted
    burned areas highlighted in red.

    ground_truth_overlay: Post-fire RGB imagery with
    reference burned areas highlighted in green.

    dnbr_overlay: Post-fire RGB imagery with dNBR-detected
    burned areas highlighted in orange.

    Prefer overlay layers when users want to see burned
    regions on satellite imagery.

    Use conversation context to identify the wildfire
    region when the user does not explicitly name it.

    This tool returns a validated map display instruction.
    It does not generate an image, calculate statistics,
    or confirm that the frontend has rendered the layer.
    """

    return create_map_action(
        wildfire_id,
        layer_id
    )


def infer_map_action(
    tool_name: str,
    tool_arguments: dict
):

    layer_id = DEFAULT_TOOL_LAYERS.get(
        tool_name
    )

    if layer_id is None:

        return None

    wildfire_id = tool_arguments.get(
        "wildfire_id"
    )

    if not wildfire_id:

        return None

    return create_map_action(
        wildfire_id,
        layer_id
    )


def main():

    print("Wildfire Map Control Test")

    print(
        "Available map layers:",
        len(LAYER_CATALOG)
    )

    print(
        "Automatic tool-layer mappings:",
        len(DEFAULT_TOOL_LAYERS)
    )

    print("\nExplicit Map Action Tests")

    passed = 0

    for layer_id in LAYER_CATALOG:

        result = show_map_layer.invoke({
            "wildfire_id": "Wildfire 1",
            "layer_id": layer_id
        })

        assert result["action"] == "show_layer"

        assert result["wildfire_id"] == (
            "wildfire_01"
        )

        assert result["layer_id"] == layer_id

        assert result["image_url"] == (
            f"/api/wildfires/wildfire_01"
            f"/layers/{layer_id}/image"
        )

        assert result["metadata_url"] == (
            f"/api/wildfires/wildfire_01"
            f"/layers/{layer_id}/metadata"
        )

        assert result["fit_bounds"] is True

        json.dumps(
            result,
            allow_nan=False
        )

        print(f"{layer_id}: PASSED")

        passed += 1

    print("\nAutomatic Map Action Tests")

    automatic_passed = 0

    for tool_name, expected_layer in (
        DEFAULT_TOOL_LAYERS.items()
    ):

        result = infer_map_action(
            tool_name,
            {
                "wildfire_id": "Wildfire 3"
            }
        )

        assert result is not None

        assert result["wildfire_id"] == (
            "wildfire_03"
        )

        assert result["layer_id"] == (
            expected_layer
        )

        print(
            f"{tool_name} -> "
            f"{expected_layer}: PASSED"
        )

        automatic_passed += 1

    print("\nNo Map Action Tests")

    no_action_tools = [
        "list_wildfires",
        "compare_wildfires",
        "compare_all_wildfires",
        "calculate_distance",
        "unknown_tool"
    ]

    for tool_name in no_action_tools:

        result = infer_map_action(
            tool_name,
            {}
        )

        assert result is None

        print(f"{tool_name}: PASSED")

    print("\nInvalid Wildfire Test")

    try:

        create_map_action(
            "Wildfire 6",
            "ai_overlay"
        )

    except ValueError:

        print(
            "Invalid wildfire rejected: PASSED"
        )

    else:

        raise AssertionError(
            "Invalid wildfire was not rejected."
        )

    print("\nInvalid Layer Test")

    try:

        create_map_action(
            "Wildfire 1",
            "invalid_layer"
        )

    except ValueError:

        print(
            "Invalid layer rejected: PASSED"
        )

    else:

        raise AssertionError(
            "Invalid layer was not rejected."
        )

    print("\nExample Map Action")

    result = create_map_action(
        "Wildfire 1",
        "ai_overlay"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )

    print("\nMap Control Test Summary")

    print(
        "Explicit layer tests:",
        f"{passed}/{len(LAYER_CATALOG)}"
    )

    print(
        "Automatic mapping tests:",
        f"{automatic_passed}/"
        f"{len(DEFAULT_TOOL_LAYERS)}"
    )

    print(
        "No-action tests:",
        f"{len(no_action_tools)}/"
        f"{len(no_action_tools)}"
    )

    print(
        "Map control verification: PASSED"
    )

    print(
        "No LLM API calls performed."
    )


if __name__ == "__main__":
    main()
