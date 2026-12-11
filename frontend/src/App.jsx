import { useEffect, useRef, useState } from "react";

import Header from "./components/Header";

import Sidebar from "./components/Sidebar";

import MapPanel from "./components/MapPanel";

import ChatPanel from "./components/ChatPanel";

import {
    getWildfires,
    getUsage,
    createSession,
    sendQuestion,
    resetSession
} from "./api";

import "./App.css";


export default function App() {

    const [wildfires, setWildfires] = useState([]);

    const [selectedWildfireId, setSelectedWildfireId] = useState(null);

    const [activeLayerId, setActiveLayerId] = useState("post_fire");

    const [sessionId, setSessionId] = useState(null);

    const [messages, setMessages] = useState([]);

    const [usage, setUsage] = useState(null);

    const [isInitializing, setIsInitializing] = useState(true);

    const [isProcessing, setIsProcessing] = useState(false);

    const [initializationError, setInitializationError] = useState("");

    const initializationRef = useRef(null);

    const processingRef = useRef(false);

    const messageCounterRef = useRef(0);


    const isReady = (
        !isInitializing
        && sessionId !== null
        && !initializationError
    );


    useEffect(() => {

        let cancelled = false;

        if (!initializationRef.current) {

            initializationRef.current = Promise.all([
                getWildfires(),
                createSession(),
                getUsage()
            ]);
        }

        async function initializeApplication() {

            try {

                const [
                    wildfireResponse,
                    sessionResponse,
                    usageResponse
                ] = await initializationRef.current;

                if (cancelled) {

                    return;
                }

                setWildfires(
                    wildfireResponse.wildfires
                );

                setSessionId(
                    sessionResponse.session_id
                );

                setUsage(
                    usageResponse
                );

            } catch (error) {

                if (cancelled) {

                    return;
                }

                setInitializationError(
                    error.message
                    || "The application could not be initialized."
                );

            } finally {

                if (!cancelled) {

                    setIsInitializing(false);
                }
            }
        }

        initializeApplication();

        return () => {

            cancelled = true;
        };

    }, []);


    useEffect(() => {

        let cancelled = false;

        async function refreshUsage() {

            if (processingRef.current) {

                return;
            }

            try {

                const updatedUsage = await getUsage();

                if (
                    !cancelled
                    && !processingRef.current
                ) {

                    setUsage(updatedUsage);
                }

            } catch {

                // Keep the last available usage information.
            }
        }

        const intervalId = window.setInterval(
            refreshUsage,
            60000
        );

        return () => {

            cancelled = true;

            window.clearInterval(intervalId);
        };

    }, []);


    function appendMessage(role, content) {

        messageCounterRef.current += 1;

        const message = {
            id: messageCounterRef.current,
            role: role,
            content: content
        };

        setMessages(previousMessages => [
            ...previousMessages,
            message
        ]);
    }


    function handleSelectWildfire(wildfireId) {

        if (processingRef.current) {

            return;
        }

        const exists = wildfires.some(
            wildfire => wildfire.demo_id === wildfireId
        );

        if (!exists) {

            return;
        }

        setSelectedWildfireId(wildfireId);

        setActiveLayerId("post_fire");
    }


    function applyMapAction(mapAction) {

        if (!mapAction) {

            return;
        }

        if (mapAction.action !== "show_layer") {

            return;
        }

        if (
            !mapAction.wildfire_id
            || !mapAction.layer_id
        ) {

            return;
        }

        const exists = wildfires.some(
            wildfire =>
                wildfire.demo_id === mapAction.wildfire_id
        );

        if (!exists) {

            return;
        }

        setSelectedWildfireId(
            mapAction.wildfire_id
        );

        setActiveLayerId(
            mapAction.layer_id
        );
    }


    async function refreshUsage() {

        try {

            const updatedUsage = await getUsage();

            setUsage(updatedUsage);

        } catch {

            // Keep the last available usage information.
        }
    }


    async function handleSendQuestion(question) {

        if (processingRef.current) {

            return;
        }

        if (!selectedWildfireId) {

            appendMessage(
                "assistant",
                "Please select a wildfire region from the left panel first."
            );

            return;
        }

        if (!isReady || !sessionId) {

            appendMessage(
                "error",
                "The assistant is not ready yet."
            );

            return;
        }

        const trimmedQuestion = question.trim();

        if (!trimmedQuestion) {

            return;
        }

        processingRef.current = true;

        setIsProcessing(true);

        appendMessage(
            "user",
            trimmedQuestion
        );

        try {

            const result = await sendQuestion(
                sessionId,
                selectedWildfireId,
                trimmedQuestion,
                activeLayerId
            );

            if (result.usage) {

                setUsage(result.usage);

            } else {

                await refreshUsage();
            }

            const answer = (
                result.answer
                || "No response was returned."
            );

            const messageRole = (
                result.status === "error"
                || result.status === "limit_reached"
                    ? "error"
                    : "assistant"
            );

            appendMessage(
                messageRole,
                answer
            );

            if (
                result.status === "success"
                && result.in_scope
            ) {

                applyMapAction(
                    result.map_action
                );
            }

        } catch (error) {

            let errorMessage = (
                error.message
                || "The request could not be completed."
            );

            if (
                error.status === 429
                && error.retryAfter > 0
            ) {

                const seconds = Math.ceil(
                    error.retryAfter
                );

                if (seconds < 60) {

                    errorMessage += (
                        ` Please try again in ${seconds} seconds.`
                    );

                } else {

                    const minutes = Math.ceil(
                        seconds / 60
                    );

                    errorMessage += (
                        ` Please try again in approximately ${minutes} minutes.`
                    );
                }
            }

            if (error.status === 404) {

                try {

                    const newSession = await createSession();

                    setSessionId(
                        newSession.session_id
                    );

                    errorMessage = (
                        "Your previous session is no longer available. " +
                        "A new session has been created. " +
                        "Please submit your question again."
                    );

                } catch {

                    errorMessage = (
                        "The session could not be restored. " +
                        "Please reload the application."
                    );
                }
            }

            appendMessage(
                "error",
                errorMessage
            );

            await refreshUsage();

        } finally {

            processingRef.current = false;

            setIsProcessing(false);
        }
    }


    async function handleResetChat() {

        if (
            processingRef.current
            || !sessionId
        ) {

            return;
        }

        processingRef.current = true;

        setIsProcessing(true);

        try {

            await resetSession(sessionId);

            setMessages([]);

            await refreshUsage();

        } catch (error) {

            if (error.status === 404) {

                try {

                    const newSession = await createSession();

                    setSessionId(
                        newSession.session_id
                    );

                    setMessages([]);

                    await refreshUsage();

                } catch {

                    appendMessage(
                        "error",
                        "The conversation could not be reset."
                    );
                }

            } else {

                appendMessage(
                    "error",
                    error.message
                    || "The conversation could not be reset."
                );
            }

        } finally {

            processingRef.current = false;

            setIsProcessing(false);
        }
    }


    return (

        <div className="app">

            <Header />

            {initializationError && (

                <div
                    className="application-error"
                    role="alert"
                >

                    <div>

                        <strong>
                            Application initialization failed.
                        </strong>

                        <p>
                            {initializationError}
                        </p>

                    </div>

                    <button
                        type="button"
                        onClick={() => window.location.reload()}
                    >

                        Reload application

                    </button>

                </div>

            )}

            <main className="app-workspace">

                <Sidebar
                    wildfires={wildfires}
                    selectedWildfireId={selectedWildfireId}
                    onSelectWildfire={handleSelectWildfire}
                    isLoading={isInitializing}
                    disabled={
                        isProcessing
                        || !isReady
                    }
                />

                <MapPanel
                    selectedWildfireId={selectedWildfireId}
                    layerId={activeLayerId}
                />

                <ChatPanel
                    messages={messages}
                    selectedWildfireId={selectedWildfireId}
                    usage={usage}
                    isLoading={isProcessing}
                    isReady={isReady}
                    onSendQuestion={handleSendQuestion}
                    onResetChat={handleResetChat}
                />

            </main>

        </div>

    );
}