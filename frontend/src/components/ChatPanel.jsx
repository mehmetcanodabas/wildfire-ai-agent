import { useEffect, useRef, useState } from "react";

import {
    Bot,
    User,
    Send,
    Trash2,
    AlertCircle
} from "lucide-react";

import ReactMarkdown from "react-markdown";

import remarkGfm from "remark-gfm";


const MAX_QUESTION_LENGTH = 2000;

const WELCOME_MESSAGE = (
    "**Welcome to wildfireAgent!**\n\n"
    + "Please select a wildfire region from the left panel "
    + "to begin your analysis.\n\n"
    + "Once selected, you can ask me about burned areas, "
    + "satellite imagery, vegetation changes, "
    + "and model performance."
);

const NO_SELECTION_MESSAGE = (
    "Please select a wildfire region from the left panel first."
);


function WildfireLoader() {

    return (

        <svg
            className="wildfire-loader-icon"
            width="20"
            height="23"
            viewBox="0 0 32 40"
            aria-hidden="true"
        >

            <path
                className="wildfire-loader-outer"
                fill="#ea580c"
                d="M17 1C21 14 31 16 30 27C29 35 23 39 15 39C5 39 0 32 2 24C3 18 9 15 9 8C13 12 13 16 14 19C20 12 17 7 17 1Z"
            />

            <path
                fill="#fbbf24"
                d="M17 20C17 26 23 27 22 32C21 38 10 39 10 32C10 27 15 25 17 20Z"
            />

        </svg>

    );
}


export default function ChatPanel({
    messages = [],
    selectedWildfireId = null,
    usage = null,
    isLoading = false,
    isReady = false,
    onSendQuestion,
    onResetChat
}) {

    const [question, setQuestion] = useState("");

    const [warning, setWarning] = useState("");

    const messagesEndRef = useRef(null);

    const dailyLimit = usage?.daily_ip_limit ?? 50;

    const remainingQuestions = (
        usage?.remaining_daily_questions
        ?? dailyLimit
    );

    const usagePercentage = Math.min(
        100,
        Math.max(
            0,
            remainingQuestions / dailyLimit * 100
        )
    );

    const quotaExceeded = remainingQuestions <= 0;


    useEffect(() => {

        messagesEndRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "end"
        });

    }, [messages, isLoading]);


    function handleQuestionChange(event) {

        const value = event.target.value;

        setQuestion(
            value.slice(0, MAX_QUESTION_LENGTH)
        );

        if (warning) {

            setWarning("");
        }
    }


    function handleSubmit(event) {

        event?.preventDefault();

        if (isLoading) {

            return;
        }

        if (!selectedWildfireId) {

            setWarning(NO_SELECTION_MESSAGE);

            return;
        }

        if (!isReady) {

            setWarning(
                "The assistant is not ready yet."
            );

            return;
        }

        if (quotaExceeded) {

            setWarning(
                "Your daily question limit has been reached."
            );

            return;
        }

        const trimmedQuestion = question.trim();

        if (!trimmedQuestion) {

            return;
        }

        setWarning("");

        setQuestion("");

        onSendQuestion(trimmedQuestion);
    }


    function handleKeyDown(event) {

        if (
            event.key === "Enter"
            && !event.shiftKey
            && !event.nativeEvent.isComposing
        ) {

            event.preventDefault();

            handleSubmit();
        }
    }


    function handleReset() {

        if (isLoading || !isReady) {

            return;
        }

        setQuestion("");

        setWarning("");

        onResetChat();
    }


    function renderMessage(message) {

        const isUser = message.role === "user";

        const isError = message.role === "error";

        return (

            <div
                key={message.id}
                className={`chat-message ${message.role}`}
            >

                <div className="message-avatar">

                    {isUser ? (

                        <User size={17} />

                    ) : isError ? (

                        <AlertCircle size={17} />

                    ) : (

                        <Bot size={17} />

                    )}

                </div>

                <div className="message-body">

                    <div className="message-role">

                        {isUser
                            ? "You"
                            : isError
                                ? "Error"
                                : "wildfireAgent"
                        }

                    </div>

                    <div className="message-content">

                        {isUser ? (

                            <p>{message.content}</p>

                        ) : (

                            <ReactMarkdown
                                remarkPlugins={[remarkGfm]}
                            >
                                {message.content}
                            </ReactMarkdown>

                        )}

                    </div>

                </div>

            </div>

        );
    }


    return (

        <section className="chat-panel">

            <div className="chat-header">

                <div className="chat-heading">

                    <Bot size={21} />

                    <h2>AI Assistant</h2>

                </div>

                <button
                    type="button"
                    className="reset-chat-button"
                    onClick={handleReset}
                    disabled={
                        isLoading
                        || !isReady
                        || messages.length === 0
                    }
                    title="Reset conversation"
                    aria-label="Reset conversation"
                >

                    <Trash2 size={17} />

                </button>

            </div>


            <div
                className="chat-messages"
                aria-live="polite"
            >

                {renderMessage({
                    id: "welcome",
                    role: "assistant",
                    content: WELCOME_MESSAGE
                })}

                {messages.map(renderMessage)}

                {isLoading && (

                    <div className="chat-message assistant">

                        <div className="message-avatar">

                            <Bot size={17} />

                        </div>

                        <div className="message-body">

                            <div className="message-role">
                                wildfireAgent
                            </div>

                            <div className="message-content">

                                <div className="thinking-indicator">

                                    <WildfireLoader />

                                    <span>
                                        Analyzing your question...
                                    </span>

                                </div>

                            </div>

                        </div>

                    </div>

                )}

                <div ref={messagesEndRef} />

            </div>


            {usage && (

                <div className="chat-usage">

                    <div className="usage-header">

                        <span>Daily questions remaining</span>

                        <strong>

                            {remainingQuestions} / {dailyLimit}

                        </strong>

                    </div>

                    <div className="usage-progress">

                        <div
                            className="usage-progress-fill"
                            style={{
                                width: `${usagePercentage}%`
                            }}
                        />

                    </div>

                    <div className="usage-reset">
                        Resets daily at 00:00 UTC
                    </div>

                </div>

            )}


            <div className="chat-input-area">

                {warning && (

                    warning !== NO_SELECTION_MESSAGE
                    || !selectedWildfireId

                ) && (

                    <div className="chat-warning">

                        <AlertCircle size={16} />

                        <span>{warning}</span>

                    </div>

                )}


                <form
                    className="chat-form"
                    onSubmit={handleSubmit}
                >

                    <textarea
                        className="chat-textarea"
                        placeholder="Ask about the selected wildfire..."
                        value={question}
                        onChange={handleQuestionChange}
                        onKeyDown={handleKeyDown}
                        maxLength={MAX_QUESTION_LENGTH}
                        rows={2}
                        disabled={
                            isLoading
                            || quotaExceeded
                        }
                        aria-label="Ask about the selected wildfire"
                    />

                    <div className="chat-input-footer">

                        <span className="character-count">

                            {question.length}/{MAX_QUESTION_LENGTH}

                        </span>

                        <button
                            type="submit"
                            className="send-button"
                            disabled={
                                isLoading
                                || (
                                    Boolean(selectedWildfireId)
                                    && (
                                        !question.trim()
                                        || !isReady
                                        || quotaExceeded
                                    )
                                )
                            }
                            title="Send question"
                            aria-label="Send question"
                        >

                            <Send size={20} />

                        </button>

                    </div>

                </form>

            </div>

        </section>

    );
}