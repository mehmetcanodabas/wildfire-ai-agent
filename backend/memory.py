from collections import OrderedDict, deque

from threading import RLock

from uuid import uuid4

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)


MAX_HISTORY_TURNS = 5

MAX_SESSIONS = 1000


class ConversationMemory:

    def __init__(
        self,
        max_history_turns=MAX_HISTORY_TURNS,
        max_sessions=MAX_SESSIONS
    ):

        if max_history_turns < 1:
            raise ValueError(
                "max_history_turns must be positive."
            )

        if max_sessions < 1:
            raise ValueError(
                "max_sessions must be positive."
            )

        self.max_history_turns = max_history_turns

        self.max_sessions = max_sessions

        self.sessions = OrderedDict()

        self.lock = RLock()


    def create_session(self):

        session_id = str(uuid4())

        with self.lock:

            self.sessions[session_id] = deque(
                maxlen=self.max_history_turns
            )

            while len(self.sessions) > self.max_sessions:

                self.sessions.popitem(last=False)

        return session_id


    def get_history(self, session_id):

        with self.lock:

            if session_id not in self.sessions:

                raise ValueError(
                    "Session does not exist."
                )

            self.sessions.move_to_end(session_id)

            history = []

            for question, answer in self.sessions[session_id]:

                history.append(
                    HumanMessage(content=question)
                )

                history.append(
                    AIMessage(content=answer)
                )

            return history


    def add_turn(
        self,
        session_id,
        question,
        answer
    ):

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string."
            )

        if not isinstance(answer, str):

            raise TypeError(
                "Answer must be a string."
            )

        if not question.strip() or not answer.strip():

            raise ValueError(
                "Question and answer cannot be empty."
            )

        with self.lock:

            if session_id not in self.sessions:

                raise ValueError(
                    "Session does not exist."
                )

            self.sessions[session_id].append(
                (question, answer)
            )

            self.sessions.move_to_end(session_id)


    def clear_session(self, session_id):

        with self.lock:

            if session_id not in self.sessions:

                raise ValueError(
                    "Session does not exist."
                )

            self.sessions[session_id].clear()

            self.sessions.move_to_end(session_id)


    def delete_session(self, session_id):

        with self.lock:

            return (
                self.sessions.pop(
                    session_id,
                    None
                )
                is not None
            )


    def get_turn_count(self, session_id):

        with self.lock:

            if session_id not in self.sessions:

                raise ValueError(
                    "Session does not exist."
                )

            return len(
                self.sessions[session_id]
            )


    def get_session_count(self):

        with self.lock:

            return len(self.sessions)


conversation_memory = ConversationMemory()


def main():

    print("Wildfire Conversation Memory Test")

    memory = ConversationMemory(
        max_history_turns=5,
        max_sessions=3
    )

    session_a = memory.create_session()

    session_b = memory.create_session()

    assert session_a != session_b

    print("\nSession creation: PASSED")

    memory.add_turn(
        session_a,
        "Analyze Wildfire 1.",
        "Wildfire 1 analysis completed."
    )

    memory.add_turn(
        session_b,
        "Analyze Wildfire 3.",
        "Wildfire 3 analysis completed."
    )

    history_a = memory.get_history(
        session_a
    )

    history_b = memory.get_history(
        session_b
    )

    assert len(history_a) == 2

    assert len(history_b) == 2

    assert history_a[0].content == (
        "Analyze Wildfire 1."
    )

    assert history_b[0].content == (
        "Analyze Wildfire 3."
    )

    print("Session isolation: PASSED")

    assert isinstance(
        history_a[0],
        HumanMessage
    )

    assert isinstance(
        history_a[1],
        AIMessage
    )

    print("Message formatting: PASSED")

    for index in range(1, 8):

        memory.add_turn(
            session_a,
            f"Question {index}",
            f"Answer {index}"
        )

    assert memory.get_turn_count(
        session_a
    ) == 5

    history_a = memory.get_history(
        session_a
    )

    assert len(history_a) == 10

    assert history_a[0].content == (
        "Question 3"
    )

    assert history_a[-1].content == (
        "Answer 7"
    )

    print("History limit: PASSED")

    print("Message ordering: PASSED")

    memory.clear_session(session_a)

    assert memory.get_turn_count(
        session_a
    ) == 0

    assert memory.get_turn_count(
        session_b
    ) == 1

    print("Session clearing: PASSED")

    deleted = memory.delete_session(
        session_a
    )

    assert deleted is True

    assert memory.get_session_count() == 1

    print("Session deletion: PASSED")

    try:

        memory.get_history(session_a)

    except ValueError:

        print("Invalid session rejection: PASSED")

    else:

        raise AssertionError(
            "Deleted session should not exist."
        )

    session_c = memory.create_session()

    session_d = memory.create_session()

    session_e = memory.create_session()

    assert memory.get_session_count() == 3

    try:

        memory.get_history(session_b)

    except ValueError:

        print("Session eviction: PASSED")

    else:

        raise AssertionError(
            "Oldest session should have been removed."
        )

    assert memory.get_history(session_c) == []

    assert memory.get_history(session_d) == []

    assert memory.get_history(session_e) == []

    print("Session limit: PASSED")

    print("\nConversation memory verification: PASSED")

    print("No LLM API calls performed.")


if __name__ == "__main__":
    main()
