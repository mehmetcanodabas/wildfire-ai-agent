from backend.agent import run_agent

from backend.memory import conversation_memory


def print_statistics(result):

    print("\nExecution Statistics")

    print("Status:", result["status"])

    print("LLM calls:", result["llm_calls"])

    print("Tool calls:", result["tool_calls"])

    print(
        "Tools used:",
        ", ".join(result["tools_used"])
        if result["tools_used"]
        else "None"
    )

    print("Input tokens:", result["input_tokens"])

    print("Output tokens:", result["output_tokens"])

    print("Total tokens:", result["total_tokens"])

    print("Memory turns:", result["history_turns"])

    print(
        "Response time:",
        f"{result['response_seconds']:.2f}s"
    )


def main():

    session_id = conversation_memory.create_session()

    statistics_enabled = True

    total_questions = 0

    total_llm_calls = 0

    total_tool_calls = 0

    total_input_tokens = 0

    total_output_tokens = 0

    total_response_time = 0.0

    print("Wildfire AI Agent")

    print(
        "Geospatial Foundation Model & "
        "Agentic AI for Wildfire Assessment"
    )

    print("\nAvailable study regions: Wildfire 1-5")

    print("\nCommands:")

    print("/reset - Clear conversation memory")

    print("/stats - Toggle execution statistics")

    print("/exit  - End conversation")

    print("\nSession started.")

    try:

        while True:

            question = input("\nYou: ").strip()

            if not question:

                continue

            command = question.lower()

            if command in {"/exit", "exit", "quit"}:

                break

            if command == "/reset":

                conversation_memory.clear_session(
                    session_id
                )

                print("\nConversation memory cleared.")

                continue

            if command == "/stats":

                statistics_enabled = (
                    not statistics_enabled
                )

                print(
                    "\nExecution statistics:",
                    "ON" if statistics_enabled
                    else "OFF"
                )

                continue

            try:

                print("\nProcessing request...\n")

                result = run_agent(
                    question,
                    session_id=session_id
                )

                print("\nAgent:")

                print(result["answer"])

                total_questions += 1

                total_llm_calls += (
                    result["llm_calls"]
                )

                total_tool_calls += (
                    result["tool_calls"]
                )

                total_input_tokens += (
                    result["input_tokens"]
                )

                total_output_tokens += (
                    result["output_tokens"]
                )

                total_response_time += (
                    result["response_seconds"]
                )

                if statistics_enabled:

                    print_statistics(result)

            except ValueError as error:

                print("\nInput error:", error)

            except Exception as error:

                print(
                    "\nThe request could not be completed."
                )

                print(
                    "Error type:",
                    type(error).__name__
                )

    except (KeyboardInterrupt, EOFError):

        print("\nConversation interrupted.")

    finally:

        print("\nSession Summary")

        print(
            "Total questions:",
            total_questions
        )

        print(
            "Total LLM calls:",
            total_llm_calls
        )

        print(
            "Total tool calls:",
            total_tool_calls
        )

        print(
            "Total input tokens:",
            total_input_tokens
        )

        print(
            "Total output tokens:",
            total_output_tokens
        )

        print(
            "Total tokens:",
            total_input_tokens + total_output_tokens
        )

        print(
            "Total response time:",
            f"{total_response_time:.2f}s"
        )

        if total_questions > 0:

            print(
                "Average response time:",
                f"{total_response_time / total_questions:.2f}s"
            )

        conversation_memory.delete_session(
            session_id
        )

        print("\nSession ended.")

        print("Goodbye!")


if __name__ == "__main__":
    main()
