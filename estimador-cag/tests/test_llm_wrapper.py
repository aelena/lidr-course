"""El wrapper frente a un LiteLLM que nunca sale del proceso."""

from types import SimpleNamespace

import pytest

from app.schemas.result import Estimation
from app.services import llm_wrapper
from app.services.llm_wrapper import LLMServiceError, provider_of, targets_for

QUESTION = [{"role": "user", "content": "Una reunión"}]
USAGE = SimpleNamespace(prompt_tokens=800, completion_tokens=90)


def _chunks(text: str, model: str, finish_reason: str = "stop") -> list[SimpleNamespace]:
    def chunk(content=None, finish=None, usage=None):
        delta = SimpleNamespace(content=content)
        choices = [] if usage else [SimpleNamespace(delta=delta, finish_reason=finish)]
        return SimpleNamespace(choices=choices, usage=usage, model=model)

    half = len(text) // 2
    return [chunk(text[:half]), chunk(text[half:]), chunk(finish=finish_reason), chunk(usage=USAGE)]


def _broken_after(chunks: list[SimpleNamespace]):
    yield from chunks
    raise RuntimeError("connection lost")


@pytest.fixture
def litellm_calls(monkeypatch):
    """Responder a LiteLLM según un guion: `answers[model]` es un texto o una excepción."""
    calls, answers = [], {}

    def answer(request):
        calls.append(request)
        outcome = answers.get(request["model"], "Hola")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def fake_completion(**request):
        outcome = answer(request)
        chunks = _chunks(outcome, request["model"].split("/")[1])
        return _broken_after(chunks[:1]) if outcome == "se corta" else iter(chunks)

    monkeypatch.setattr(llm_wrapper.litellm, "completion", fake_completion)
    return SimpleNamespace(calls=calls, answers=answers)


@pytest.fixture
def fallback(spending, monkeypatch):
    """Configurar un modelo de Anthropic como respaldo del de OpenAI, con una key para él."""
    monkeypatch.setattr(spending, "llm_fallback_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(spending, "anthropic_api_key", type(spending.openai_api_key)("clave"))


def _stream(model="gpt-4o-mini", **options):
    """Los deltas de un streaming y la respuesta completa que devuelve."""
    deltas, stream = [], llm_wrapper.stream(model, "Sistema", QUESTION, max_tokens=500, **options)
    while True:
        try:
            deltas.append(next(stream))
        except StopIteration as done:
            return deltas, done.value


def _complete(model="gpt-4o-mini", **options):
    return _stream(model, **options)[1]


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("gpt-4o-mini", "openai"),
        ("claude-haiku-4-5", "anthropic"),
        ("anthropic/claude-haiku-4-5", "anthropic"),
        ("gemini/gemini-2.5-flash", "gemini"),
        ("un-modelo-cualquiera", "openai"),  # el proveedor configurado
    ],
)
def test_the_provider_is_read_from_the_model_name(model, provider):
    assert provider_of(model) == provider


def test_without_a_fallback_only_the_configured_model_is_tried():
    assert [target.model for target in targets_for("gpt-4o-mini")] == ["openai/gpt-4o-mini"]


def test_the_fallback_backs_the_configured_model_only(fallback):
    assert [target.model for target in targets_for("gpt-4o-mini")] == [
        "openai/gpt-4o-mini",
        "anthropic/claude-haiku-4-5",
    ]
    assert [target.model for target in targets_for("gpt-4o")] == ["openai/gpt-4o"]


def test_a_fallback_without_a_key_is_left_out(spending, monkeypatch):
    monkeypatch.setattr(spending, "llm_fallback_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(spending, "anthropic_api_key", None)

    assert [target.model for target in targets_for("gpt-4o-mini")] == ["openai/gpt-4o-mini"]


def test_a_call_sends_the_prompt_the_limits_and_the_key_of_its_provider(
    litellm_calls, spending, monkeypatch
):
    monkeypatch.setattr(spending, "llm_timeout_seconds", 12)
    monkeypatch.setattr(spending, "llm_retries", 3)

    completion = _complete(reasoning_effort="high")

    assert litellm_calls.calls == [
        {
            "model": "openai/gpt-4o-mini",
            "api_key": "test-key",
            "messages": [{"role": "system", "content": "Sistema"}, *QUESTION],
            "max_tokens": 500,
            "timeout": 12,
            "num_retries": 3,
            "drop_params": True,
            "reasoning_effort": "high",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]
    assert (completion.text, completion.finish_reason) == ("Hola", "stop")
    assert (completion.input_tokens, completion.output_tokens) == (800, 90)
    assert completion.model == "gpt-4o-mini"


def test_optional_parameters_are_not_sent_unless_asked(litellm_calls):
    _complete()

    assert not {"reasoning_effort", "response_format"} & set(litellm_calls.calls[0])


def test_the_shape_of_the_answer_is_forced_on_every_model(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o-mini"] = RuntimeError("503")

    _complete(response_format=Estimation)

    assert [call["response_format"] for call in litellm_calls.calls] == [Estimation, Estimation]


def test_when_the_model_fails_the_fallback_answers(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o-mini"] = RuntimeError("503")

    completion = _complete()

    assert [call["model"] for call in litellm_calls.calls] == [
        "openai/gpt-4o-mini",
        "anthropic/claude-haiku-4-5",
    ]
    assert litellm_calls.calls[1]["api_key"] == "clave"
    assert completion.model == "claude-haiku-4-5"


def test_when_every_model_fails_the_error_names_them(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o-mini"] = RuntimeError("503")
    litellm_calls.answers["anthropic/claude-haiku-4-5"] = RuntimeError("overloaded")

    with pytest.raises(LLMServiceError, match="openai/gpt-4o-mini, anthropic/claude-haiku-4-5"):
        _complete()


def test_a_model_chosen_in_the_request_has_no_fallback(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o"] = RuntimeError("503")

    with pytest.raises(LLMServiceError):
        _complete("gpt-4o")

    assert [call["model"] for call in litellm_calls.calls] == ["openai/gpt-4o"]


def test_a_stream_yields_the_text_and_returns_tokens_and_finish_reason(litellm_calls):
    deltas, completion = _stream()

    assert deltas == ["Ho", "la"]
    assert (completion.text, completion.finish_reason) == ("Hola", "stop")
    assert (completion.input_tokens, completion.output_tokens) == (800, 90)
    assert litellm_calls.calls[0]["stream"] is True
    assert litellm_calls.calls[0]["stream_options"] == {"include_usage": True}


def test_a_stream_that_cannot_start_moves_to_the_fallback(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o-mini"] = RuntimeError("503")

    deltas, completion = _stream()

    assert "".join(deltas) == "Hola"
    assert completion.model == "claude-haiku-4-5"


def test_a_stream_that_breaks_halfway_is_not_continued_by_the_fallback(litellm_calls, fallback):
    litellm_calls.answers["openai/gpt-4o-mini"] = "se corta"

    with pytest.raises(LLMServiceError):
        _stream()

    assert [call["model"] for call in litellm_calls.calls] == ["openai/gpt-4o-mini"]


def test_a_question_with_a_file_is_not_sent_to_another_provider(litellm_calls, fallback):
    """El de respaldo no podría abrirlo: un archivo solo existe donde se subió."""
    litellm_calls.answers["openai/gpt-4o-mini"] = RuntimeError("down")
    parts = [{"type": "text", "text": "Hola"}, {"type": "file", "file": {"file_id": "file-1"}}]

    with pytest.raises(LLMServiceError):
        next(llm_wrapper.stream("gpt-4o-mini", "Sistema", [{"role": "user", "content": parts}], max_tokens=5))

    assert [call["model"] for call in litellm_calls.calls] == ["openai/gpt-4o-mini"]
