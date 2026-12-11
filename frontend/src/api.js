const API_BASE_URL = "/api";


async function request(endpoint, options = {}) {

    const response = await fetch(
        `${API_BASE_URL}${endpoint}`,
        {
            ...options,

            headers: {
                "Content-Type": "application/json",
                ...options.headers
            }
        }
    );

    const data = await response.json();

    if (!response.ok) {

        const detail = data.detail;

        let message = "An unexpected error occurred.";

        if (typeof detail === "string") {

            message = detail;

        } else if (detail?.message) {

            message = detail.message;

        } else if (response.status === 422) {

            message = "Invalid request parameters.";
        }

        const error = new Error(message);

        error.status = response.status;

        error.reason = detail?.reason ?? null;

        error.retryAfter = Number(
            response.headers.get("Retry-After")
            ?? detail?.retry_after
            ?? 0
        );

        throw error;
    }

    return data;
}


export function getHealth() {

    return request("/health");
}


export function getWildfires() {

    return request("/wildfires");
}


export function getWildfireInfo(wildfireId) {

    return request(
        `/wildfires/${encodeURIComponent(wildfireId)}`
    );
}


export function getUsage() {

    return request("/usage");
}


export function createSession() {

    return request("/session", {
        method: "POST"
    });
}


export function sendQuestion(
    sessionId,
    selectedWildfireId,
    question,
    activeLayerId = null
) {

    return request("/chat", {

        method: "POST",

        body: JSON.stringify({
            session_id: sessionId,
            selected_wildfire_id: selectedWildfireId,
            question: question,
            active_layer_id: activeLayerId
        })
    });
}


export function resetSession(sessionId) {

    return request("/session/reset", {

        method: "POST",

        body: JSON.stringify({
            session_id: sessionId
        })
    });
}


export function deleteSession(sessionId) {

    return request(
        `/session/${encodeURIComponent(sessionId)}`,
        {
            method: "DELETE"
        }
    );
}


export function getLayerMetadata(
    wildfireId,
    layerId
) {

    const region = encodeURIComponent(wildfireId);

    const layer = encodeURIComponent(layerId);

    return request(
        `/wildfires/${region}/layers/${layer}/metadata`
    );
}


export function getLayerImageUrl(
    wildfireId,
    layerId
) {

    const region = encodeURIComponent(wildfireId);

    const layer = encodeURIComponent(layerId);

    return (
        `${API_BASE_URL}/wildfires/${region}` +
        `/layers/${layer}/image`
    );
}