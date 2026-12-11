import { useEffect, useState } from "react";

import {
    MapContainer,
    TileLayer,
    ImageOverlay,
    useMap
} from "react-leaflet";

import {
    Map,
    LoaderCircle,
    AlertCircle,
    Satellite
} from "lucide-react";

import {
    getLayerMetadata,
    getLayerImageUrl
} from "../api";

import "leaflet/dist/leaflet.css";


function MapController({ bounds }) {

    const map = useMap();

    useEffect(() => {

        if (!bounds) {

            return;
        }

        let animationFrame = null;

        function updateMapSize() {

            if (animationFrame !== null) {

                cancelAnimationFrame(animationFrame);
            }

            animationFrame = requestAnimationFrame(() => {

                const container = map.getContainer();

                if (
                    container.clientWidth === 0
                    || container.clientHeight === 0
                ) {

                    return;
                }

                map.invalidateSize({
                    animate: false,
                    pan: false
                });

                map.fitBounds(bounds, {
                    padding: [20, 20],
                    maxZoom: 16,
                    animate: false
                });

                animationFrame = null;
            });
        }

        const observer = new ResizeObserver(
            updateMapSize
        );

        observer.observe(
            map.getContainer()
        );

        updateMapSize();

        return () => {

            observer.disconnect();

            if (animationFrame !== null) {

                cancelAnimationFrame(animationFrame);
            }
        };

    }, [map, bounds]);

    return null;
}


export default function MapPanel({
    selectedWildfireId = null,
    layerId = "post_fire"
}) {

    const [layerResult, setLayerResult] = useState(null);

    const [imageStatus, setImageStatus] = useState(null);

    const [opacity, setOpacity] = useState(1);

    const requestKey = selectedWildfireId
        ? `${selectedWildfireId}:${layerId}`
        : null;

    const currentResult = (
        layerResult?.key === requestKey
            ? layerResult
            : null
    );

    const metadata = currentResult?.metadata ?? null;

    const error = currentResult?.error ?? null;

    const isLoading = (
        requestKey !== null
        && currentResult === null
    );

    const imageLoaded = (
        imageStatus?.key === requestKey
        && imageStatus?.status === "loaded"
    );

    const imageFailed = (
        imageStatus?.key === requestKey
        && imageStatus?.status === "error"
    );


    useEffect(() => {

        if (!selectedWildfireId || !layerId) {

            return;
        }

        let cancelled = false;

        const key = `${selectedWildfireId}:${layerId}`;

        async function loadLayer() {

            try {

                const result = await getLayerMetadata(
                    selectedWildfireId,
                    layerId
                );

                if (cancelled) {

                    return;
                }

                if (
                    !Array.isArray(result.bounds)
                    || result.bounds.length !== 2
                    || !result.bounds.every(
                        point =>
                            Array.isArray(point)
                            && point.length === 2
                            && point.every(Number.isFinite)
                    )
                    || result.crs !== "EPSG:3857"
                ) {

                    throw new Error(
                        "Invalid geographic layer metadata."
                    );
                }

                setImageStatus(null);

                setLayerResult({
                    key: key,
                    metadata: result,
                    error: null
                });

            } catch (error) {

                if (cancelled) {

                    return;
                }

                setLayerResult({
                    key: key,
                    metadata: null,
                    error: error.message
                });
            }
        }

        loadLayer();

        return () => {

            cancelled = true;
        };

    }, [selectedWildfireId, layerId]);


    if (!selectedWildfireId) {

        return (

            <section className="map-panel">

                <div className="map-placeholder">

                    <Map
                        size={48}
                        strokeWidth={1.4}
                    />

                    <h2>No wildfire selected</h2>

                    <p>
                        Select a wildfire region from the
                        left panel to begin your analysis.
                    </p>

                </div>

            </section>
        );
    }


    if (isLoading) {

        return (

            <section className="map-panel">

                <div className="map-placeholder">

                    <LoaderCircle
                        size={36}
                        className="spinner"
                    />

                    <h2>Loading satellite imagery</h2>

                    <p>
                        Preparing the selected map layer...
                    </p>

                </div>

            </section>
        );
    }


    if (error || imageFailed) {

        return (

            <section className="map-panel">

                <div className="map-placeholder map-error">

                    <AlertCircle size={36} />

                    <h2>Map layer unavailable</h2>

                    <p>
                        {error || "The image could not be loaded."}
                    </p>

                </div>

            </section>
        );
    }


    if (!metadata) {

        return null;
    }


    const imageUrl = (
        metadata.image_url
        || getLayerImageUrl(
            selectedWildfireId,
            layerId
        )
    );

    const wildfireNumber = Number(
        selectedWildfireId.split("_").pop()
    );

    const wildfireName = `Wildfire ${wildfireNumber}`;

    const layerName = (
        metadata.layer_name
        || metadata.name
        || layerId.replaceAll("_", " ")
    );


    return (

        <section className="map-panel">

            <div className="map-header">

                <div className="map-heading">

                    <Satellite size={20} />

                    <div>

                        <h2>{wildfireName}</h2>

                        <p>{layerName}</p>

                    </div>

                </div>

            </div>

            <div className="map-content">

                <MapContainer
                    key={requestKey}
                    bounds={metadata.bounds}
                    scrollWheelZoom={true}
                    zoomControl={true}
                    zoomSnap={0.1}
                    zoomDelta={0.5}
                    minZoom={3}
                    maxZoom={19}
                    className="leaflet-map"
                >

                    <TileLayer
                        url={
                            "https://server.arcgisonline.com/" +
                            "ArcGIS/rest/services/" +
                            "World_Imagery/MapServer/tile/" +
                            "{z}/{y}/{x}"
                        }
                        attribution={
                            "Imagery &copy; Esri, Maxar, " +
                            "Earthstar Geographics, " +
                            "and the GIS User Community"
                        }
                        maxZoom={19}
                    />

                    <ImageOverlay
                        url={imageUrl}
                        bounds={metadata.bounds}
                        opacity={opacity}
                        zIndex={10}
                        eventHandlers={{
                            load: () => {

                                setImageStatus({
                                    key: requestKey,
                                    status: "loaded"
                                });
                            },

                            error: () => {

                                setImageStatus({
                                    key: requestKey,
                                    status: "error"
                                });
                            }
                        }}
                    />

                    <MapController
                        bounds={metadata.bounds}
                    />

                </MapContainer>

                {!imageLoaded && (

                    <div className="map-loading-overlay">

                        <LoaderCircle
                            size={24}
                            className="spinner"
                        />

                        <span>Loading image...</span>

                    </div>

                )}

                <div className="opacity-control">

                    <label
                        htmlFor="overlay-opacity"
                        className="opacity-label"
                    >
                        Overlay opacity: {Math.round(opacity * 100)}%
                    </label>

                    <input
                        id="overlay-opacity"
                        type="range"
                        min="0"
                        max="1"
                        step="0.05"
                        value={opacity}
                        onChange={(event) => {

                            setOpacity(
                                Number(event.target.value)
                            );
                        }}
                        className="opacity-slider"
                    />

                    <div className="opacity-scale">

                        <span>Basemap</span>

                        <span>Sentinel-2</span>

                    </div>

                </div>

            </div>

            <div className="map-footer">

                <span>Sentinel-2</span>

                <span>20 m source resolution</span>

                <span>EPSG:3857</span>

            </div>

        </section>
    );
}