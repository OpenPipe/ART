from pathlib import Path

import pytest

pytest.importorskip("langchain_openai")
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,  # noqa: E402
)
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.prompt_values import ChatPromptValue  # noqa: E402

from art import Trajectory  # noqa: E402
from art.langgraph.llm_wrapper import (  # noqa: E402
    LoggingLLM,
    create_messages_from_logs,
)
from art.langgraph.logging import FileLogger


class NonSerializable:
    pass


def test_file_logger_keeps_structured_logs_in_memory(tmp_path: Path):
    log_path = tmp_path / "rollout"
    logger = FileLogger(str(log_path))
    entry = {"input": NonSerializable(), "output": NonSerializable()}

    logger.log("completion-id", entry)

    assert logger.load_logs() == [("completion-id", entry)]
    assert not log_path.with_suffix(".pkl").exists()
    assert log_path.read_text().startswith("completion-id: ")


def test_file_logger_load_logs_returns_copy(tmp_path: Path):
    logger = FileLogger(str(tmp_path / "rollout"))
    logger.log("completion-id", {"output": "ok"})

    logs = logger.load_logs()
    logs.append(("other-id", {"output": "mutated"}))

    assert logger.load_logs() == [("completion-id", {"output": "ok"})]


@pytest.mark.parametrize(
    "prompt",
    [
        [HumanMessage(content="hello")],
        ChatPromptValue(messages=[HumanMessage(content="hello")]),
        "hello",
    ],
)
def test_create_messages_from_logs_reads_in_memory_entries(tmp_path: Path, prompt):
    logger = FileLogger(str(tmp_path / "rollout"))
    model = LoggingLLM(FakeListChatModel(responses=["hi"]), logger)
    model.invoke(prompt)

    trajectory = create_messages_from_logs(logger, Trajectory())

    assert trajectory.messages() == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
