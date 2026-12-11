from functools import lru_cache
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import URLError, HTTPError

import json
import time

from pyproj import Geod

from backend.data_loader import (
    list_wildfires,
    get_wildfire_info
)


GEOCODING_URL = (
    "https://geocoding.geo.census.gov"
    "/geocoder/geographies/coordinates"
)

GEOCODING_TIMEOUT = 15

GEOD = Geod(ellps="WGS84")


def get_geography_names(geographies, layer_name):

    names = []

    for item in geographies.get(layer_name, []):

        name = item.get("NAME")

        if name and name not in names:

            names.append(name)

    return names


@lru_cache(maxsize=32)
def lookup_coordinates(latitude, longitude):

    if not -90 <= latitude <= 90:

        raise ValueError("Invalid latitude.")

    if not -180 <= longitude <= 180:

        raise ValueError("Invalid longitude.")

    parameters = {
        "x": longitude,
        "y": latitude,
        "benchmark": "Public_AR_Current",
        "vintage": "Current_Current",
        "format": "json"
    }

    request_url = (
        f"{GEOCODING_URL}?"
        f"{urlencode(parameters)}"
    )

    request = Request(
        request_url,
        headers={
            "User-Agent": "WildfireAIResearchDemo/1.0",
            "Accept": "application/json"
        }
    )

    try:

        with urlopen(
            request,
            timeout=GEOCODING_TIMEOUT
        ) as response:

            payload = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:

        raise RuntimeError(
            f"Geocoding HTTP error: {error.code}"
        ) from error

    except (URLError, TimeoutError) as error:

        raise RuntimeError(
            f"Geocoding service unavailable: {error}"
        ) from error

    except (ValueError, UnicodeError) as error:

        raise RuntimeError(
            "Invalid geocoding response."
        ) from error

    geographies = (
        payload.get("result", {})
        .get("geographies", {})
    )

    states = get_geography_names(
        geographies,
        "States"
    )

    counties = get_geography_names(
        geographies,
        "Counties"
    )

    incorporated_places = get_geography_names(
        geographies,
        "Incorporated Places"
    )

    census_designated_places = get_geography_names(
        geographies,
        "Census Designated Places"
    )

    county_subdivisions = get_geography_names(
        geographies,
        "County Subdivisions"
    )

    if not states:

        raise RuntimeError(
            "No matching US geography was found."
        )

    places = list(dict.fromkeys(
        incorporated_places
        + census_designated_places
    ))

    return {
        "country": "United States",

        "country_code": "US",

        "states": states,

        "counties": counties,

        "places": places,

        "county_subdivisions": (
            county_subdivisions
        ),

        "source": "U.S. Census Bureau Geocoder",

        "source_url": request_url,

        "geography_vintage": "Current_Current"
    }


def reverse_geocode(demo_id):

    start_time = time.perf_counter()

    info = get_wildfire_info(demo_id)

    latitude = info["latitude"]

    longitude = info["longitude"]

    result = {
        "demo_id": demo_id,

        "display_name": info["display_name"],

        "latitude": latitude,

        "longitude": longitude,

        "pre_fire_timestamp": (
            info["pre_fire_timestamp"]
        ),

        "post_fire_timestamp": (
            info["post_fire_timestamp"]
        )
    }

    try:

        geography = lookup_coordinates(
            latitude,
            longitude
        )

    except RuntimeError as error:

        result.update({
            "status": "unavailable",

            "error": str(error),

            "country": None,

            "states": [],

            "counties": [],

            "places": [],

            "interpretation_note": (
                "Reverse geocoding is currently "
                "unavailable. The satellite image "
                "coordinates remain valid."
            )
        })

        return result

    result.update(geography)

    result["status"] = "success"

    result["calculation_seconds"] = round(
        time.perf_counter() - start_time,
        6
    )

    result["interpretation_note"] = (
        "Administrative geography refers to the "
        "center of the selected satellite image, "
        "not necessarily the entire image footprint "
        "or wildfire perimeter. "
        "Place information may be unavailable "
        "in rural regions. The returned geography "
        "uses current administrative boundaries."
    )

    return result


def calculate_distance(demo_id_a, demo_id_b):

    info_a = get_wildfire_info(demo_id_a)

    info_b = get_wildfire_info(demo_id_b)

    latitude_a = info_a["latitude"]
    longitude_a = info_a["longitude"]

    latitude_b = info_b["latitude"]
    longitude_b = info_b["longitude"]

    forward_azimuth, _, distance_m = GEOD.inv(
        longitude_a,
        latitude_a,
        longitude_b,
        latitude_b
    )

    distance_km = distance_m / 1000

    bearing = (
        float(forward_azimuth) % 360
        if distance_m > 0
        else None
    )

    return {
        "from_wildfire": {
            "demo_id": demo_id_a,

            "display_name": (
                info_a["display_name"]
            ),

            "latitude": latitude_a,

            "longitude": longitude_a
        },

        "to_wildfire": {
            "demo_id": demo_id_b,

            "display_name": (
                info_b["display_name"]
            ),

            "latitude": latitude_b,

            "longitude": longitude_b
        },

        "distance_m": round(
            float(distance_m), 2
        ),

        "distance_km": round(
            float(distance_km), 4
        ),

        "initial_bearing_degrees": (
            round(bearing, 4)
            if bearing is not None
            else None
        ),

        "method": (
            "Geodesic distance on WGS84 ellipsoid"
        ),

        "distance_scope": (
            "Center-to-center distance between "
            "the selected satellite image footprints"
        )
    }


def format_names(names):

    return ", ".join(names) if names else "N/A"


def main():

    print("Wildfire Geographic Tools Test")

    wildfires = list_wildfires()

    print("Available wildfires:", len(wildfires))

    print("\nReverse Geocoding")

    successful_lookups = 0

    for wildfire in wildfires:

        demo_id = wildfire["demo_id"]

        print(f"\nAnalyzing {demo_id}")

        result = reverse_geocode(demo_id)

        print(
            "Latitude:",
            result["latitude"]
        )

        print(
            "Longitude:",
            result["longitude"]
        )

        if result["status"] == "success":

            successful_lookups += 1

            print(
                "Country:",
                result["country"]
            )

            print(
                "State:",
                format_names(result["states"])
            )

            print(
                "County:",
                format_names(result["counties"])
            )

            print(
                "Place:",
                format_names(result["places"])
            )

            print(
                "County subdivision:",
                format_names(
                    result["county_subdivisions"]
                )
            )

            print(
                "Source:",
                result["source"]
            )

            print(
                "Lookup time:",
                f"{result['calculation_seconds']:.4f}s"
            )

            print("Status: PASSED")

        else:

            print("Error:", result["error"])

            print("Status: UNAVAILABLE")

        time.sleep(1)

    print("\nReverse Geocoding Summary")

    print(
        "Successful lookups:",
        f"{successful_lookups}/{len(wildfires)}"
    )

    print("\nGeodesic Distance Tests")

    distance_test_count = 0

    for index, first in enumerate(wildfires):

        for second in wildfires[index + 1:]:

            result = calculate_distance(
                first["demo_id"],
                second["demo_id"]
            )

            reverse_result = calculate_distance(
                second["demo_id"],
                first["demo_id"]
            )

            assert result["distance_km"] > 0

            assert (
                result["distance_km"]
                == reverse_result["distance_km"]
            )

            distance_test_count += 1

            print(
                first["display_name"],
                "<->",
                second["display_name"],
                "|",
                f"{result['distance_km']:.2f} km"
            )

    for wildfire in wildfires:

        same_location = calculate_distance(
            wildfire["demo_id"],
            wildfire["demo_id"]
        )

        assert same_location["distance_m"] == 0

    print("\nDistance pairs tested:", distance_test_count)

    print("Distance calculation verification: PASSED")

    print(
        "Geocoding verification:",
        "PASSED"
        if successful_lookups == len(wildfires)
        else "INCOMPLETE"
    )

    print(
        "Geographic tools verification:",
        "PASSED"
        if successful_lookups == len(wildfires)
        else "PARTIAL"
    )

    print("No wildfire history lookup performed.")

    print("No demo metadata modified.")


if __name__ == "__main__":
    main()
