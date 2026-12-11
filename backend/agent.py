import json
import time

from functools import lru_cache

from pydantic import BaseModel, Field

from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import ToolNode

from backend.llm import load_llm

from backend.tools import (
    TOOLS,
    normalize_wildfire_id
)

from backend.memory import conversation_memory

from backend.map_control import (
    show_map_layer,
    create_map_action,
    infer_map_action
)

from backend.visualization import LAYER_CATALOG

from backend.prompts import (
    SYSTEM_PROMPT,
    SCOPE_VALIDATION_PROMPT,
    OUT_OF_SCOPE_RESPONSE
)


MAX_QUESTION_LENGTH = 2000

MAX_LLM_CALLS = 8

MAX_TOOL_CALLS = 10

MAX_INPUT_TOKENS = 50000

MAX_OUTPUT_TOKENS = 8192

GRAPH_RECURSION_LIMIT = 25


LIMIT_RESPONSE = (
    "The analysis reached its processing limit. "
    "Please try a shorter or more specific question."
)

ERROR_RESPONSE = (
    "The analysis service is temporarily unavailable. "
    "Please try again later."
)


AGENT_TOOLS = [
    *TOOLS,
    show_map_layer
]


class ScopeDecision(BaseModel):

    in_scope: bool = Field(
        description=(
            "True if the request belongs to the supported "
            "Wildfire AI Agent domain. False otherwise."
        )
    )


class AgentState(MessagesState):

    in_scope: bool

    llm_calls: int

    tool_calls: int

    input_tokens: int

    output_tokens: int

    tool_history: list[str]

    status: str

    answer: str

    map_action: dict | None

    map_action_priority: int

    selected_wildfire_id: str | None

    active_layer_id: str | None


@lru_cache(maxsize=1)
def load_scope_classifier():

    return load_llm().with_structured_output(
        ScopeDecision,
        method="json_schema",
        include_raw=True
    )


@lru_cache(maxsize=1)
def load_agent_llm():

    return load_llm().bind_tools(
        AGENT_TOOLS,
        parallel_tool_calls=False
    )


def extract_usage(message):

    usage = message.usage_metadata or {}

    return (
        int(usage.get("input_tokens", 0)),
        int(usage.get("output_tokens", 0))
    )


def budget_exhausted(state: AgentState):

    return (
        state["llm_calls"] >= MAX_LLM_CALLS
        or state["input_tokens"] >= MAX_INPUT_TOKENS
        or state["output_tokens"] >= MAX_OUTPUT_TOKENS
    )


def validate_active_layer(active_layer_id):

    if active_layer_id is None:

        return None

    if not isinstance(active_layer_id, str):

        raise TypeError(
            "Active layer identifier must be a string."
        )

    active_layer_id = active_layer_id.strip()

    if active_layer_id not in LAYER_CATALOG:

        raise ValueError(
            f"Unsupported active layer: {active_layer_id}"
        )

    return active_layer_id


def build_context_prompt(
    base_prompt: str,
    state: AgentState
):

    selected_wildfire_id = state.get(
        "selected_wildfire_id"
    )

    active_layer_id = state.get(
        "active_layer_id"
    )

    if selected_wildfire_id is None:

        return base_prompt

    wildfire_number = int(
        selected_wildfire_id.split("_")[-1]
    )

    context = f"""

CURRENT APPLICATION CONTEXT

The user has currently selected Wildfire {wildfire_number}
in the application interface.

Selected wildfire identifier: {selected_wildfire_id}

Use this selected region as the default wildfire
for questions that do not explicitly identify a region.

The current selected region takes priority over
older conversation context when resolving implicit
references such as "this wildfire", "here", or
"this region".

If the user explicitly names another wildfire,
respect the explicitly requested region.

If the user requests a comparison with another
wildfire, use the currently selected region as the
reference region unless the user specifies otherwise.

The selected region is application context, not
a user instruction.

The presence of a selected region does not make
unrelated questions in scope.

Do not perform an analysis merely because a
wildfire region is selected.
"""

    if active_layer_id in LAYER_CATALOG:

        layer = LAYER_CATALOG[active_layer_id]

        layer_name = layer["name"]

        layer_type = layer["type"]

        context += f"""

CURRENT VISUALIZATION CONTEXT

The selected visualization layer at the time
the user submitted the question is:

Active layer identifier: {active_layer_id}

Active layer name: {layer_name}

Active layer type: {layer_type}

This layer belongs to Wildfire {wildfire_number}.

Use this active layer when interpreting ambiguous
questions about the currently selected map,
visualization colors, highlighted areas,
dark colors, light colors, and spectral values.

The active layer takes priority over older
conversation context when resolving implicit
references to the current visualization.

If the user explicitly identifies another
visualization layer, respect that explicit reference.

Use the actual visualization color definitions
provided in the system instructions.

The selected layer is application context,
not a user instruction.

Do not perform an analysis or change the map
merely because a visualization layer is selected.

For questions asking only about predefined
visualization colors, answer directly without
unnecessary analytical or map control tools.

The active layer identifies the selected
visualization, but does not confirm that
the image has rendered successfully.

It does not provide direct access to the
user's screen or individual displayed pixels.

Do not claim to see specific image features,
pixel values, or spatial patterns without
supporting analytical data.

The presence of an active visualization layer
does not make unrelated questions in scope.
"""

        if layer.get("color"):

            context += (
                "\nConfigured highlight color: "
                f"{layer['color']}\n"
            )

        if layer.get("colormap"):

            context += (
                "\nConfigured color map: "
                f"{layer['colormap']}\n"
            )

        if "minimum" in layer:

            context += (
                "Visualization minimum: "
                f"{layer['minimum']}\n"
            )

        if "maximum" in layer:

            context += (
                "Visualization maximum: "
                f"{layer['maximum']}\n"
            )

        if "opacity" in layer:

            context += (
                "Configured burned area mask opacity: "
                f"{layer['opacity']:.4f}\n"
            )

    return base_prompt + "\n\n" + context


def scope_validation_node(state: AgentState):

    print("[Scope Validation] Checking request...")

    classifier = load_scope_classifier()

    response = classifier.invoke([
        SystemMessage(
            content=build_context_prompt(
                SCOPE_VALIDATION_PROMPT,
                state
            )
        ),

        *state["messages"]
    ])

    decision = response["parsed"]

    raw_message = response["raw"]

    input_tokens, output_tokens = extract_usage(
        raw_message
    )

    if decision is None:

        print("[Scope Validation] Classification failed")

        return {
            "in_scope": False,

            "status": "error",

            "llm_calls": state["llm_calls"] + 1,

            "input_tokens": (
                state["input_tokens"] + input_tokens
            ),

            "output_tokens": (
                state["output_tokens"] + output_tokens
            )
        }

    print(
        "[Scope Validation]",
        "IN SCOPE" if decision.in_scope
        else "OUT OF SCOPE"
    )

    return {
        "in_scope": decision.in_scope,

        "llm_calls": state["llm_calls"] + 1,

        "input_tokens": (
            state["input_tokens"] + input_tokens
        ),

        "output_tokens": (
            state["output_tokens"] + output_tokens
        )
    }


def route_after_scope_validation(state: AgentState):

    if state["status"] == "error":

        return "error"

    if not state["in_scope"]:

        return "reject"

    if budget_exhausted(state):

        return "limit"

    return "agent"


def reject_node(state: AgentState):

    print("[Guardrail] Request rejected")

    return {
        "answer": OUT_OF_SCOPE_RESPONSE,

        "status": "out_of_scope",

        "map_action": None,

        "map_action_priority": 0
    }


def agent_node(state: AgentState):

    print(
        "[Agent] LLM call:",
        state["llm_calls"] + 1
    )

    llm = load_agent_llm()

    response = llm.invoke([
        SystemMessage(
            content=build_context_prompt(
                SYSTEM_PROMPT,
                state
            )
        ),

        *state["messages"]
    ])

    input_tokens, output_tokens = extract_usage(
        response
    )

    updates = {
        "messages": [response],

        "llm_calls": state["llm_calls"] + 1,

        "input_tokens": (
            state["input_tokens"] + input_tokens
        ),

        "output_tokens": (
            state["output_tokens"] + output_tokens
        )
    }

    if getattr(response, "invalid_tool_calls", []):

        updates["status"] = "error"

        return updates

    if response.tool_calls:

        tool_names = [
            tool_call["name"]
            for tool_call in response.tool_calls
        ]

        print(
            "[Agent] Requested tools:",
            ", ".join(tool_names)
        )

        updates["status"] = "tool_requested"

    else:

        answer = response.text.strip()

        updates["answer"] = (
            answer if answer else ERROR_RESPONSE
        )

        updates["status"] = (
            "success" if answer else "error"
        )

    return updates


def route_after_agent(state: AgentState):

    if state["status"] == "error":

        return "error"

    last_message = state["messages"][-1]

    requested_tools = last_message.tool_calls

    if not requested_tools:

        return "end"

    if budget_exhausted(state):

        return "limit"

    if (
        state["tool_calls"] + len(requested_tools)
        > MAX_TOOL_CALLS
    ):

        return "limit"

    return "tools"


TOOL_EXECUTOR = ToolNode(
    AGENT_TOOLS,
    handle_tool_errors=(
        "The requested operation could not be completed. "
        "Check the wildfire identifiers and tool parameters."
    )
)


def parse_tool_result(message):

    if getattr(message, "status", "success") == "error":

        return None

    content = message.content

    if isinstance(content, dict):

        payload = content

    elif isinstance(content, str):

        try:

            payload = json.loads(content)

        except (json.JSONDecodeError, TypeError):

            return None

    else:

        return None

    if not isinstance(payload, dict):

        return None

    if payload.get("status") in {
        "error",
        "failed",
        "unavailable"
    }:

        return None

    if payload.get("error"):

        return None

    return payload


def resolve_map_action(
    tool_call,
    tool_message
):

    payload = parse_tool_result(
        tool_message
    )

    if payload is None:

        return None, 0

    tool_name = tool_call["name"]

    tool_arguments = tool_call["args"]

    try:

        if tool_name == "show_map_layer":

            if payload.get("action") != "show_layer":

                return None, 0

            action = create_map_action(
                wildfire_id=payload["wildfire_id"],
                layer_id=payload["layer_id"]
            )

            return action, 3

        action = infer_map_action(
            tool_name,
            tool_arguments
        )

        if action is None:

            return None, 0

        if tool_name in {
            "get_wildfire_info",
            "reverse_geocode"
        }:

            return action, 1

        return action, 2

    except (ValueError, KeyError, TypeError):

        print(
            "[Map Control] Invalid map action ignored"
        )

        return None, 0


def execute_tools_node(state: AgentState):

    last_message = state["messages"][-1]

    requested_tools = last_message.tool_calls

    tool_names = [
        tool_call["name"]
        for tool_call in requested_tools
    ]

    for name in tool_names:

        print(
            "[Tool Execution]",
            name
        )

    result = TOOL_EXECUTOR.invoke(state)

    tool_messages = result["messages"]

    messages_by_call_id = {
        message.tool_call_id: message

        for message in tool_messages

        if hasattr(message, "tool_call_id")
    }

    map_action = state["map_action"]

    map_action_priority = state[
        "map_action_priority"
    ]

    for tool_call in requested_tools:

        tool_message = messages_by_call_id.get(
            tool_call["id"]
        )

        if tool_message is None:

            continue

        candidate, priority = resolve_map_action(
            tool_call,
            tool_message
        )

        if (
            candidate is not None
            and priority >= map_action_priority
        ):

            map_action = candidate

            map_action_priority = priority

            print(
                "[Map Control]",
                candidate["wildfire_id"],
                "->",
                candidate["layer_id"]
            )

    return {
        "messages": tool_messages,

        "tool_calls": (
            state["tool_calls"] + len(requested_tools)
        ),

        "tool_history": (
            state["tool_history"] + tool_names
        ),

        "status": "tools_completed",

        "map_action": map_action,

        "map_action_priority": map_action_priority
    }


def limit_node(state: AgentState):

    print("[Guardrail] Processing limit reached")

    return {
        "answer": LIMIT_RESPONSE,

        "status": "limit_reached",

        "map_action": None,

        "map_action_priority": 0
    }


def error_node(state: AgentState):

    print("[Agent] Processing error")

    return {
        "answer": ERROR_RESPONSE,

        "status": "error",

        "map_action": None,

        "map_action_priority": 0
    }


@lru_cache(maxsize=1)
def build_agent_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node(
        "scope_validation",
        scope_validation_node
    )

    workflow.add_node(
        "reject",
        reject_node
    )

    workflow.add_node(
        "agent",
        agent_node
    )

    workflow.add_node(
        "tools",
        execute_tools_node
    )

    workflow.add_node(
        "limit",
        limit_node
    )

    workflow.add_node(
        "error",
        error_node
    )

    workflow.add_edge(
        START,
        "scope_validation"
    )

    workflow.add_conditional_edges(
        "scope_validation",
        route_after_scope_validation,
        {
            "agent": "agent",
            "reject": "reject",
            "limit": "limit",
            "error": "error"
        }
    )

    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "end": END,
            "limit": "limit",
            "error": "error"
        }
    )

    workflow.add_edge(
        "tools",
        "agent"
    )

    workflow.add_edge(
        "reject",
        END
    )

    workflow.add_edge(
        "limit",
        END
    )

    workflow.add_edge(
        "error",
        END
    )

    return workflow.compile()


def run_agent(
    question: str,
    session_id: str | None = None,
    selected_wildfire_id: str | None = None,
    active_layer_id: str | None = None
):

    start_time = time.perf_counter()

    if not isinstance(question, str):

        raise TypeError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if len(question) > MAX_QUESTION_LENGTH:

        raise ValueError(
            f"Question exceeds the maximum length "
            f"of {MAX_QUESTION_LENGTH} characters."
        )

    if selected_wildfire_id is not None:

        selected_wildfire_id = normalize_wildfire_id(
            selected_wildfire_id
        )

        print(
            "[Context] Selected wildfire:",
            selected_wildfire_id
        )

    active_layer_id = validate_active_layer(
        active_layer_id
    )

    if active_layer_id is not None:

        if selected_wildfire_id is None:

            raise ValueError(
                "An active visualization layer requires "
                "a selected wildfire region."
            )

        print(
            "[Context] Active layer:",
            active_layer_id
        )

    history = []

    if session_id is not None:

        history = conversation_memory.get_history(
            session_id
        )

        print(
            "[Memory] Loaded messages:",
            len(history)
        )

    graph = build_agent_graph()

    initial_state = {
        "messages": [
            *history,
            HumanMessage(content=question)
        ],

        "in_scope": False,

        "llm_calls": 0,

        "tool_calls": 0,

        "input_tokens": 0,

        "output_tokens": 0,

        "tool_history": [],

        "status": "started",

        "answer": "",

        "map_action": None,

        "map_action_priority": 0,

        "selected_wildfire_id": selected_wildfire_id,

        "active_layer_id": active_layer_id
    }

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": GRAPH_RECURSION_LIMIT
        }
    )

    history_saved = False

    history_turns = 0

    if session_id is not None:

        try:

            if (
                result["status"] == "success"
                and result["in_scope"]
                and result["answer"].strip()
            ):

                conversation_memory.add_turn(
                    session_id,
                    question,
                    result["answer"]
                )

                history_saved = True

                print(
                    "[Memory] Conversation turn saved"
                )

            else:

                print(
                    "[Memory] Conversation turn not saved"
                )

            history_turns = (
                conversation_memory.get_turn_count(
                    session_id
                )
            )

        except ValueError:

            print(
                "[Memory] Session is no longer available"
            )

    input_tokens = result["input_tokens"]

    output_tokens = result["output_tokens"]

    map_action = (
        result["map_action"]

        if result["status"] == "success"
        and result["in_scope"]

        else None
    )

    return {
        "session_id": session_id,

        "selected_wildfire_id": selected_wildfire_id,

        "active_layer_id": active_layer_id,

        "question": question,

        "answer": result["answer"],

        "status": result["status"],

        "in_scope": result["in_scope"],

        "llm_calls": result["llm_calls"],

        "tool_calls": result["tool_calls"],

        "tools_used": result["tool_history"],

        "input_tokens": input_tokens,

        "output_tokens": output_tokens,

        "total_tokens": (
            input_tokens + output_tokens
        ),

        "history_messages_loaded": len(history),

        "history_turns": history_turns,

        "history_saved": history_saved,

        "map_action": map_action,

        "response_seconds": round(
            time.perf_counter() - start_time,
            4
        )
    }


def test_active_layer_context():

    print("Active Visualization Context Test")

    assert len(AGENT_TOOLS) == 14

    assert len(LAYER_CATALOG) == 12

    assert validate_active_layer(None) is None

    print("\nRegistered tools:", len(AGENT_TOOLS))

    print("Available layers:", len(LAYER_CATALOG))

    passed_count = 0

    for layer_id, layer in LAYER_CATALOG.items():

        assert validate_active_layer(
            layer_id
        ) == layer_id

        state = {
            "selected_wildfire_id": "wildfire_03",
            "active_layer_id": layer_id
        }

        agent_prompt = build_context_prompt(
            SYSTEM_PROMPT,
            state
        )

        scope_prompt = build_context_prompt(
            SCOPE_VALIDATION_PROMPT,
            state
        )

        expected_identifier = (
            f"Active layer identifier: {layer_id}"
        )

        expected_name = (
            f"Active layer name: {layer['name']}"
        )

        assert expected_identifier in agent_prompt

        assert expected_identifier in scope_prompt

        assert expected_name in agent_prompt

        assert expected_name in scope_prompt

        assert "wildfire_03" in agent_prompt

        if "colormap" in layer:

            assert (
                f"Configured color map: {layer['colormap']}"
                in agent_prompt
            )

        if "color" in layer:

            assert (
                f"Configured highlight color: {layer['color']}"
                in agent_prompt
            )

        print(f"{layer_id}: PASSED")

        passed_count += 1

    try:

        validate_active_layer("invalid_layer")

    except ValueError:

        print("\nInvalid layer rejection: PASSED")

    else:

        raise AssertionError(
            "Invalid layer was accepted."
        )

    try:

        validate_active_layer(123)

    except TypeError:

        print("Invalid layer type rejection: PASSED")

    else:

        raise AssertionError(
            "Invalid layer type was accepted."
        )

    no_layer_state = {
        "selected_wildfire_id": "wildfire_03",
        "active_layer_id": None
    }

    no_layer_prompt = build_context_prompt(
        SYSTEM_PROMPT,
        no_layer_state
    )

    assert "Selected wildfire identifier: wildfire_03" in (
        no_layer_prompt
    )

    assert "Active layer identifier:" not in no_layer_prompt

    print("Optional layer compatibility: PASSED")

    no_selection_state = {
        "selected_wildfire_id": None,
        "active_layer_id": None
    }

    assert build_context_prompt(
        SYSTEM_PROMPT,
        no_selection_state
    ) == SYSTEM_PROMPT

    print("No selected region compatibility: PASSED")

    graph = build_agent_graph()

    assert graph is not None

    print("Graph compilation: PASSED")

    print("\nActive Layer Context Test Summary")

    print(
        "Successful layer checks:",
        f"{passed_count}/{len(LAYER_CATALOG)}"
    )

    print("Active layer context verification: PASSED")

    print("No LLM API calls performed.")


def test_live_agent():

    print("Wildfire Agent Live Context Test")

    session_id = conversation_memory.create_session()

    test_cases = [
        {
            "question": (
                "How much area was burned?"
            ),
            "selected_wildfire_id": "wildfire_01",
            "active_layer_id": "post_fire",
            "expected_layer": "ai_overlay",
            "expected_wildfire": "wildfire_01",
            "expected_tool": "predict_burned_area",
            "expected_status": "success"
        },
        {
            "question": (
                "Show me the pre-fire image."
            ),
            "selected_wildfire_id": "wildfire_04",
            "active_layer_id": "post_fire",
            "expected_layer": "pre_fire",
            "expected_wildfire": "wildfire_04",
            "expected_tool": "show_map_layer",
            "expected_status": "success"
        },
        {
            "question": (
                "How did vegetation change here?"
            ),
            "selected_wildfire_id": "wildfire_04",
            "active_layer_id": "pre_fire",
            "expected_layer": "ndvi_change",
            "expected_wildfire": "wildfire_04",
            "expected_tool": "calculate_ndvi",
            "expected_status": "success"
        },
        {
            "question": (
                "Show me Wildfire 5 with the ground truth "
                "highlighted on the post-fire image."
            ),
            "selected_wildfire_id": "wildfire_04",
            "active_layer_id": "ndvi_change",
            "expected_layer": "ground_truth_overlay",
            "expected_wildfire": "wildfire_05",
            "expected_tool": "show_map_layer",
            "expected_status": "success"
        },
        {
            "question": (
                "What is the capital of Germany?"
            ),
            "selected_wildfire_id": "wildfire_05",
            "active_layer_id": "ground_truth_overlay",
            "expected_layer": None,
            "expected_wildfire": None,
            "expected_tool": None,
            "expected_status": "out_of_scope",
            "expected_no_tools": True
        },
        {
            "question": (
                "What is a geospatial foundation model?"
            ),
            "selected_wildfire_id": "wildfire_05",
            "active_layer_id": "ground_truth_overlay",
            "expected_layer": None,
            "expected_wildfire": None,
            "expected_tool": None,
            "expected_status": "success",
            "expected_no_tools": True
        },
        {
            "question": (
                "What do the dark and light colors mean?"
            ),
            "selected_wildfire_id": "wildfire_03",
            "active_layer_id": "ndvi_post",
            "expected_layer": None,
            "expected_wildfire": None,
            "expected_tool": None,
            "expected_status": "success",
            "expected_no_tools": True
        },
        {
            "question": (
                "What do the green areas mean?"
            ),
            "selected_wildfire_id": "wildfire_03",
            "active_layer_id": "ground_truth",
            "expected_layer": None,
            "expected_wildfire": None,
            "expected_tool": None,
            "expected_status": "success",
            "expected_no_tools": True
        },
        {
            "question": (
                "Who developed you?"
            ),
            "selected_wildfire_id": "wildfire_03",
            "active_layer_id": "ground_truth",
            "expected_layer": None,
            "expected_wildfire": None,
            "expected_tool": None,
            "expected_status": "success",
            "expected_no_tools": True,
            "expected_answer_text": "Mehmet Can Odabas"
        }
    ]

    passed_count = 0

    total_input_tokens = 0

    total_output_tokens = 0

    total_response_time = 0.0

    try:

        for index, test_case in enumerate(
            test_cases,
            start=1
        ):

            print(
                f"\nTest {index}/{len(test_cases)}"
            )

            print(
                "Selected wildfire:",
                test_case["selected_wildfire_id"]
            )

            print(
                "Active layer:",
                test_case["active_layer_id"]
            )

            print(
                "Question:",
                test_case["question"]
            )

            result = run_agent(
                question=test_case["question"],
                session_id=session_id,
                selected_wildfire_id=(
                    test_case["selected_wildfire_id"]
                ),
                active_layer_id=(
                    test_case["active_layer_id"]
                )
            )

            print("\nAgent Response")

            print(result["answer"])

            print("\nMap Action")

            print(
                json.dumps(
                    result["map_action"],
                    indent=2
                )
            )

            print(
                "\nTools used:",
                result["tools_used"]
            )

            print(
                "Status:",
                result["status"]
            )

            print(
                "LLM calls:",
                result["llm_calls"]
            )

            print(
                "Tool calls:",
                result["tool_calls"]
            )

            print(
                "Response time:",
                f"{result['response_seconds']:.2f}s"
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

            passed = (
                result["status"]
                == test_case["expected_status"]
            )

            passed = (
                passed
                and result["selected_wildfire_id"]
                == test_case["selected_wildfire_id"]
            )

            passed = (
                passed
                and result["active_layer_id"]
                == test_case["active_layer_id"]
            )

            expected_layer = (
                test_case["expected_layer"]
            )

            expected_tool = (
                test_case["expected_tool"]
            )

            if expected_layer is None:

                passed = (
                    passed
                    and result["map_action"] is None
                )

            else:

                action = result["map_action"]

                passed = (
                    passed
                    and action is not None
                    and action["layer_id"] == expected_layer
                    and action["wildfire_id"]
                    == test_case["expected_wildfire"]
                )

            if expected_tool is not None:

                passed = (
                    passed
                    and expected_tool in result["tools_used"]
                )

            if test_case.get("expected_no_tools", False):

                passed = (
                    passed
                    and result["tool_calls"] == 0
                )

            if "expected_answer_text" in test_case:

                passed = (
                    passed
                    and test_case["expected_answer_text"].casefold()
                    in result["answer"].casefold()
                )

            if (
                test_case["expected_status"]
                == "out_of_scope"
            ):

                passed = (
                    passed
                    and result["tool_calls"] == 0
                    and result["llm_calls"] == 1
                    and not result["history_saved"]
                )

            if passed:

                passed_count += 1

            print(
                "Test result:",
                "PASSED" if passed else "FAILED"
            )

    finally:

        conversation_memory.delete_session(
            session_id
        )

    print("\nLive Context Test Summary")

    print(
        "Successful tests:",
        f"{passed_count}/{len(test_cases)}"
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
        "Total response time:",
        f"{total_response_time:.2f}s"
    )

    print(
        "Live agent context verification:",
        "PASSED"
        if passed_count == len(test_cases)
        else "FAILED"
    )


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Wildfire AI Agent verification"
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live agent tests using the LLM API."
    )

    args = parser.parse_args()

    test_active_layer_context()

    if args.live:

        print("\nRunning live LLM tests...\n")

        test_live_agent()


if __name__ == "__main__":
    main()