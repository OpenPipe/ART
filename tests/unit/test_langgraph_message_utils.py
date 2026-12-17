from langchain_core.messages import HumanMessage

from art.langgraph.message_utils import convert_langgraph_messages


def test_convert_langgraph_messages_passes_dict_messages_through() -> None:
    dict_message = {"role": "user", "content": "hello"}

    converted = convert_langgraph_messages(
        [dict_message, HumanMessage(content="from LangChain")]
    )

    assert converted == [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "from LangChain"},
    ]
    assert converted[0] is dict_message
