import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tinker import EncodedTextChunk, ModelInput
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import Tokenizer

from art.tinker.renderers import get_renderer_name
from art.tinker_native.data import convert_openai_messages_to_renderer_format

_TOOL_PARSER_CONTRACT = json.loads(
    (Path(__file__).parents[1] / "support/qwen_tool_parser_contract.json").read_text()
)


class FakeTokenizer:
    name_or_path = "fake/qwen3_5"

    _SPECIAL_TOKENS = ("<|im_end|>", "<think>", "</think>")

    def __init__(self) -> None:
        self._text_to_id: dict[str, int] = {}
        self._id_to_text: dict[int, str] = {}
        self._next_id = 100
        for idx, token in enumerate(self._SPECIAL_TOKENS, start=1):
            self._text_to_id[token] = idx
            self._id_to_text[idx] = token

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        idx = 0
        while idx < len(text):
            matched = False
            for special in self._SPECIAL_TOKENS:
                if text.startswith(special, idx):
                    tokens.append(self._text_to_id[special])
                    idx += len(special)
                    matched = True
                    break
            if matched:
                continue

            char = text[idx]
            if char not in self._text_to_id:
                self._text_to_id[char] = self._next_id
                self._id_to_text[self._next_id] = char
                self._next_id += 1
            tokens.append(self._text_to_id[char])
            idx += 1
        return tokens

    def decode(self, tokens: int | list[int]) -> str:
        if isinstance(tokens, int):
            return self._id_to_text[tokens]
        return "".join(self._id_to_text[token] for token in tokens)


def _decode_model_input(tokenizer: FakeTokenizer, model_input: ModelInput) -> str:
    tokens: list[int] = []
    for chunk in model_input.chunks:
        assert isinstance(chunk, EncodedTextChunk), (
            f"Unexpected non-text chunk: {chunk!r}"
        )
        tokens.extend(list(chunk.tokens))
    return tokenizer.decode(tokens)


def _get_test_renderer(name: str, tokenizer: FakeTokenizer) -> renderers.Renderer:
    return renderers.get_renderer(name, cast(Tokenizer, tokenizer))


def test_get_renderer_name_autodetects_qwen3_5() -> None:
    assert get_renderer_name("Qwen/Qwen3.5-35B-A3B") == "qwen3_5_disable_thinking"


def test_tinker_normalizes_tool_arguments_for_mapping_templates():
    from art.tinker.server import OpenAICompatibleTinkerServerWorker

    class Tokenizer:
        chat_template = (
            "{% for k, v in tool_call.function.arguments.items() %}{{ k }}{% endfor %}"
        )

        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
            return [1, 2]

    worker = OpenAICompatibleTinkerServerWorker(
        _renderers={"model": cast(Any, SimpleNamespace(tokenizer=Tokenizer()))}
    )
    message = {
        "role": "assistant",
        "tool_calls": [{"function": {"name": "lookup", "arguments": '{"x": 1}'}}],
    }
    assert asyncio.run(worker.prompt_tokens("model", cast(Any, [message]), None)) == [
        1,
        2,
    ]
    assert message["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'


@pytest.mark.parametrize("parallel", [False, True, None])
def test_tinker_serial_projection_does_not_certify_hidden_actions(
    parallel, monkeypatch
):
    from art.tinker.server import OpenAICompatibleTinkerServerWorker

    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())

        def decode(self, tokens, **kwargs):
            return bytes([tokens] if isinstance(tokens, int) else tokens).decode()

    tokenizer = Tokenizer()
    sampled = tokenizer.encode("\nthought#firstsecondEND")
    logprobs = [-0.25] * len(sampled)
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "thought",
        "tool_calls": [
            {
                "id": "first",
                "type": "function",
                "function": {"name": "first", "arguments": "{}"},
            }
        ],
    }
    renderer = SimpleNamespace(
        tokenizer=tokenizer,
        parse_response=lambda tokens: (message, True),
        to_openai_message=lambda value: value,
    )
    worker = OpenAICompatibleTinkerServerWorker(
        _renderers={"model": cast(Any, renderer)}
    )

    async def render(base_model, messages, tools, **kwargs):
        assistant = messages[-1]
        return tokenizer.encode(
            "prompt:thought#"
            + "".join(
                call["function"]["name"] for call in assistant.get("tool_calls", [])
            )
            + "END"
        )

    monkeypatch.setattr(worker, "prompt_tokens", render)
    response = SimpleNamespace(
        sequences=[
            SimpleNamespace(tokens=sampled, logprobs=logprobs, stop_reason="stop")
        ]
    )
    result, entries = asyncio.run(
        worker.chat_completion_and_prefixes(
            "model",
            cast(Any, response),
            "model",
            tokenizer.encode("prompt:"),
            tokenizer.encode("prompt:"),
            [],
            None,
            parallel_tool_calls=parallel,
        )
    )
    canonical = tokenizer.encode("prompt:thought#firstEND")
    assert any(rendered == canonical for rendered, _, _ in entries) == (
        parallel is not False
    )
    if parallel is False:
        normalized = [raw for rendered, raw, _ in entries if rendered != raw]
        assert normalized
        assert all(b"first" not in bytes(raw) for raw in normalized)
    # Exact raw-to-raw observations remain safe, including every sampled call.
    assert any(
        rendered == raw == tokenizer.encode("prompt:") + sampled
        for rendered, raw, _ in entries
    )
    assert result.usage is not None and result.usage.completion_tokens == len(sampled)
    result_logprobs = result.choices[0].logprobs
    assert result_logprobs is not None and result_logprobs.content is not None
    assert [item.logprob for item in result_logprobs.content] == logprobs
    assert [item.token for item in result_logprobs.content] == [
        f"token_id:{token}" for token in sampled
    ]


def test_qwen3_5_generation_prompt_matches_hf_suffixes() -> None:
    tokenizer = FakeTokenizer()

    renderer = _get_test_renderer("qwen3_5", tokenizer)
    prompt = renderer.build_generation_prompt(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Interim answer"},
        ]
    )
    rendered = _decode_model_input(tokenizer, prompt)
    assert (
        "<|im_start|>assistant\n<think>\n\n</think>\n\nInterim answer<|im_end|>"
        in rendered
    )
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")

    disable_renderer = _get_test_renderer("qwen3_5_disable_thinking", tokenizer)
    disable_prompt = disable_renderer.build_generation_prompt([])
    disable_rendered = _decode_model_input(tokenizer, disable_prompt)
    assert disable_rendered == "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_qwen3_5_parse_response_handles_xml_tool_calls() -> None:
    tokenizer = FakeTokenizer()
    renderer = _get_test_renderer("qwen3_5_disable_thinking", tokenizer)

    response = tokenizer.encode(f"{_TOOL_PARSER_CONTRACT['model_output']}<|im_end|>")

    message, success = renderer.parse_response(response)

    assert success is True or getattr(success, "value", None) == "stop_sequence"
    assert message["content"] == [
        {"type": "thinking", "thinking": "reasoning"},
        {"type": "text", "text": "Answer first.\n\n"},
    ]
    assert "unparsed_tool_calls" not in message
    normalized_tool_calls = [
        {
            "name": tool_call.function.name,
            "arguments": json.loads(tool_call.function.arguments),
        }
        for tool_call in message["tool_calls"]
    ]
    assert normalized_tool_calls == _TOOL_PARSER_CONTRACT["expected_tool_calls"]


def test_qwen3_5_to_openai_message_uses_mapping_tool_arguments() -> None:
    tokenizer = FakeTokenizer()
    renderer = _get_test_renderer("qwen3_5", tokenizer)

    message: renderers.Message = {
        "role": "assistant",
        "content": [
            renderers.ThinkingPart(type="thinking", thinking="reason"),
            renderers.TextPart(type="text", text="Answer"),
        ],
        "tool_calls": [
            renderers.ToolCall(
                function=renderers.ToolCall.FunctionBody(
                    name="lookup_weather",
                    arguments=json.dumps({"city": "San Francisco", "days": 3}),
                )
            )
        ],
    }

    openai_message = renderer.to_openai_message(message)

    assert openai_message["content"] == "Answer"
    assert openai_message["reasoning_content"] == "reason"
    assert openai_message["tool_calls"][0]["function"]["arguments"] == {
        "city": "San Francisco",
        "days": 3,
    }


def test_convert_openai_messages_to_renderer_format_stringifies_dict_arguments() -> (
    None
):
    tokenizer = FakeTokenizer()
    renderer = _get_test_renderer("qwen3_5", tokenizer)

    converted = convert_openai_messages_to_renderer_format(
        [
            {
                "role": "assistant",
                "content": "Calling a tool",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "lookup_weather",
                            "arguments": {"city": "San Francisco", "days": 3},
                        },
                    }
                ],
            }
        ],
        tools=None,
        renderer=renderer,
    )

    tool_call = converted[0]["tool_calls"][0]
    assert tool_call.function.name == "lookup_weather"
    assert json.loads(tool_call.function.arguments) == {
        "city": "San Francisco",
        "days": 3,
    }


def test_convert_openai_messages_to_renderer_format_keeps_tools_without_system() -> (
    None
):
    renderer = _get_test_renderer("qwen3_5", FakeTokenizer())
    tools = [{"type": "function", "function": {"name": "lookup_weather"}}]
    user = {"role": "user", "content": "Weather in Paris?"}

    converted = convert_openai_messages_to_renderer_format(
        [user], tools=tools, renderer=renderer
    )

    # An empty system message is the same request.
    assert converted == convert_openai_messages_to_renderer_format(
        [{"role": "system", "content": ""}, user], tools=tools, renderer=renderer
    )
    assert [message["role"] for message in converted] == ["system", "user"]
    assert "lookup_weather" in converted[0]["content"]


def test_get_renderer_supports_kimi_k25_factory() -> None:
    tokenizer = FakeTokenizer()

    renderer = _get_test_renderer("kimi_k25", tokenizer)

    assert renderer.__class__.__name__ == "KimiK25Renderer"
