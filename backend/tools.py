import json

from langchain_core.tools import tool

from backend import data_loader
from backend import segmentation
from backend import dnbr
from backend import ndvi
from backend import comparison
from backend import geography


def normalize_wildfire_id(wildfire_id: str) -> str:

    value = wildfire_id.strip().lower()

    value = value.replace("wildfire", "")

    value = value.strip(" _-")

    if not value.isdigit():

        raise ValueError(
            "Invalid wildfire ID. "
            "Select a wildfire from 1 to 5."
        )

    number = int(value)

    demo_id = f"wildfire_{number:02d}"

    data_loader.get_catalog_entry(demo_id)

    return demo_id


@tool
def list_wildfires() -> list:

    """List all available wildfire regions, their IDs,
    center coordinates and satellite acquisition dates.
    Use this tool to discover available regions."""

    return data_loader.list_wildfires()


@tool
def get_wildfire_info(wildfire_id: str) -> dict:

    """Retrieve metadata for a selected wildfire region,
    including coordinates, satellite acquisition dates,
    image dimensions, spatial resolution and CRS.

    The wildfire_id can be a number from 1 to 5,
    a display name such as Wildfire 1,
    or an internal ID such as wildfire_01.

    Acquisition dates are not actual wildfire event dates.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return data_loader.get_wildfire_info(demo_id)


@tool
def predict_burned_area(wildfire_id: str) -> dict:

    """Estimate the burned area of a selected wildfire
    using live TerraMind-based decoder inference.

    Returns the estimated area in hectares and square
    kilometers, burned percentage and pixel statistics.

    Use this tool for AI-based burned area assessment.
    Results apply only to the selected image footprint.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return segmentation.predict_burned_area(demo_id)


@tool
def evaluate_segmentation(wildfire_id: str) -> dict:

    """Evaluate AI segmentation against the reference
    ground truth mask for a selected wildfire.

    Returns precision, recall, F1, IoU, false positive
    rate, confusion matrix counts and burned area error.

    Use this tool for questions about AI model accuracy.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return segmentation.evaluate_segmentation(demo_id)


@tool
def calculate_dnbr(wildfire_id: str) -> dict:

    """Perform live differenced Normalized Burn Ratio
    analysis for a selected wildfire.

    Returns pre-fire and post-fire NBR statistics,
    dNBR statistics and estimated burned area using
    the validation-selected threshold of 0.23.

    High dNBR indicates spectral change potentially
    associated with burning, not confirmed fire damage
    or independently validated burn severity.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return dnbr.calculate_dnbr(demo_id)


@tool
def evaluate_dnbr(wildfire_id: str) -> dict:

    """Evaluate dNBR-based burned area detection against
    the reference ground truth mask.

    Returns precision, recall, F1, IoU, false positive
    rate and burned area estimation error.

    Use this tool for questions about dNBR accuracy.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return dnbr.evaluate_dnbr(demo_id)


@tool
def calculate_ndvi(wildfire_id: str) -> dict:

    """Calculate pre-fire NDVI, post-fire NDVI and NDVI
    change statistics across the selected image.

    NDVI change is defined as post-fire minus pre-fire.

    Negative values indicate decreasing NDVI, while
    positive values indicate increasing NDVI.

    NDVI change alone does not establish wildfire-caused
    vegetation loss.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return ndvi.calculate_ndvi(demo_id)


@tool
def analyze_burned_area_ndvi(wildfire_id: str) -> dict:

    """Analyze NDVI changes separately within AI-predicted
    burned and unburned regions.

    Combines live AI segmentation with NDVI analysis.

    Use this tool to compare vegetation index changes
    inside and outside the predicted burned region.

    The regions are model predictions rather than
    ground truth. Results do not establish causal
    vegetation loss or validated burn severity.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return ndvi.analyze_burned_area_ndvi(demo_id)


@tool
def compare_detection_methods(wildfire_id: str) -> dict:

    """Compare AI segmentation and dNBR detection for
    one wildfire region against the reference mask.

    Returns differences in F1, IoU, precision, recall,
    false positive rate and burned area estimation error.

    Use this tool to determine which detection method
    performs better for a selected wildfire.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return comparison.compare_detection_methods(demo_id)


@tool
def compare_wildfires(wildfire_ids: list[str]) -> dict:

    """Compare two or more selected wildfire regions.

    Provide a list of wildfire IDs, for example
    ["1", "3", "5"].

    Compares AI-predicted burned area, dNBR results,
    NDVI changes and geographic metadata.

    Returns regional statistics and rankings without
    using ground truth for burned area estimation.

    Areas refer to selected image footprints rather
    than the total extent of actual wildfire events.
    """

    demo_ids = [
        normalize_wildfire_id(wildfire_id)
        for wildfire_id in wildfire_ids
    ]

    return comparison.compare_wildfires(demo_ids)


@tool
def compare_all_wildfires() -> dict:

    """Perform a comprehensive comparison of all five
    available wildfire regions.

    Returns regional rankings, burned area statistics,
    NDVI changes, individual detection metrics and
    aggregated AI versus dNBR performance.

    Use this tool for questions about overall model
    performance, global F1, macro F1, IoU, area MAE,
    or rankings across all available regions.

    Results describe five spatially separated test
    patches and are not a general wildfire benchmark.
    """

    return comparison.compare_all_wildfires()


@tool
def reverse_geocode(wildfire_id: str) -> dict:

    """Determine the geographic location of a selected
    wildfire image using the U.S. Census Bureau Geocoder.

    Returns country, state, county, census subdivision
    and place information when available.

    Use this tool for location-related questions.

    Administrative geography refers to the image center.
    A census subdivision is not necessarily a city.
    This tool does not identify historical wildfire names
    or actual wildfire occurrence dates.
    """

    demo_id = normalize_wildfire_id(wildfire_id)

    return geography.reverse_geocode(demo_id)


@tool
def calculate_distance(
    wildfire_id_a: str,
    wildfire_id_b: str
) -> dict:

    """Calculate the geodesic distance between the
    center coordinates of two selected wildfire images.

    Returns distance in meters and kilometers, together
    with the initial geographic bearing.

    Use this tool for distance comparisons between
    wildfire regions.

    This is not a road distance or a distance between
    wildfire perimeter boundaries.
    """

    demo_id_a = normalize_wildfire_id(wildfire_id_a)

    demo_id_b = normalize_wildfire_id(wildfire_id_b)

    return geography.calculate_distance(
        demo_id_a,
        demo_id_b
    )


TOOLS = [
    list_wildfires,
    get_wildfire_info,
    predict_burned_area,
    evaluate_segmentation,
    calculate_dnbr,
    evaluate_dnbr,
    calculate_ndvi,
    analyze_burned_area_ndvi,
    compare_detection_methods,
    compare_wildfires,
    compare_all_wildfires,
    reverse_geocode,
    calculate_distance
]


def main():

    print("Wildfire Agent Tools Test")

    print("Registered tools:", len(TOOLS))

    tool_names = [
        registered_tool.name
        for registered_tool in TOOLS
    ]

    assert len(tool_names) == len(set(tool_names))

    assert len(TOOLS) == 13

    print("\nRegistered Tool Schemas")

    for registered_tool in TOOLS:

        print(
            registered_tool.name,
            "|",
            list(registered_tool.args.keys())
        )

    print("\nWildfire ID Normalization Tests")

    test_ids = [
        "1",
        "01",
        "Wildfire 1",
        "Wildfire 01",
        "wildfire_01"
    ]

    for test_id in test_ids:

        normalized_id = normalize_wildfire_id(
            test_id
        )

        assert normalized_id == "wildfire_01"

        print(
            f"{test_id} -> {normalized_id}"
        )

    for invalid_id in ["0", "6", "invalid"]:

        try:

            normalize_wildfire_id(invalid_id)

        except ValueError:

            print(
                f"Invalid ID rejected: {invalid_id}"
            )

        else:

            raise AssertionError(
                f"Invalid ID accepted: {invalid_id}"
            )

    print("\nExecuting Registered Tools")

    test_cases = [
        (list_wildfires, {}),

        (
            get_wildfire_info,
            {"wildfire_id": "1"}
        ),

        (
            predict_burned_area,
            {"wildfire_id": "1"}
        ),

        (
            evaluate_segmentation,
            {"wildfire_id": "1"}
        ),

        (
            calculate_dnbr,
            {"wildfire_id": "1"}
        ),

        (
            evaluate_dnbr,
            {"wildfire_id": "1"}
        ),

        (
            calculate_ndvi,
            {"wildfire_id": "1"}
        ),

        (
            analyze_burned_area_ndvi,
            {"wildfire_id": "1"}
        ),

        (
            compare_detection_methods,
            {"wildfire_id": "1"}
        ),

        (
            compare_wildfires,
            {"wildfire_ids": ["1", "5"]}
        ),

        (
            compare_all_wildfires,
            {}
        ),

        (
            reverse_geocode,
            {"wildfire_id": "1"}
        ),

        (
            calculate_distance,
            {
                "wildfire_id_a": "1",
                "wildfire_id_b": "5"
            }
        )
    ]

    successful_tests = 0

    for registered_tool, arguments in test_cases:

        print(
            f"\nTesting: {registered_tool.name}"
        )

        result = registered_tool.invoke(arguments)

        serialized_result = json.dumps(
            result,
            allow_nan=False,
            ensure_ascii=False
        )

        assert result is not None

        print(
            "JSON response size:",
            len(serialized_result.encode("utf-8")),
            "bytes"
        )

        if registered_tool.name == "reverse_geocode":

            if result["status"] != "success":

                print("Status: UNAVAILABLE")

                print(
                    "Reason:",
                    result.get("error")
                )

                continue

        successful_tests += 1

        print("Status: PASSED")

    print("\nTool Test Summary")

    print(
        "Successful tests:",
        f"{successful_tests}/{len(test_cases)}"
    )

    print(
        "Tool registration verification: PASSED"
    )

    print(
        "Tool execution verification:",
        "PASSED"
        if successful_tests == len(test_cases)
        else "PARTIAL"
    )

    print("No LLM API calls performed.")


if __name__ == "__main__":
    main()
