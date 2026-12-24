import pytest

from app.pipeline.translate import (
    ChainTranslator,
    IdentityTranslator,
    LLMTranslator,
    TranslationError,
    TranslationResult,
    Translator,
    build_translator,
)


class Boom(Translator):
    name = "boom"

    def translate(self, texts, source_lang, target_lang, context=None):
        raise TranslationError("upstream down")


class Upper(Translator):
    name = "upper"

    def translate(self, texts, source_lang, target_lang, context=None):
        return TranslationResult([text.upper() for text in texts], self.name)


def test_chain_falls_back_to_next_provider():
    logs = []
    chain = ChainTranslator([Boom(), Upper()], log=logs.append)
    result = chain.translate(["hello"], "en", "id")
    assert result.texts == ["HELLO"]
    assert result.provider == "upper"
    assert any("boom" in message for message in logs)


def test_chain_ends_with_identity_when_all_fail():
    chain = ChainTranslator([Boom()])
    result = chain.translate(["hello"], "en", "id")
    assert result.texts == ["hello"]
    assert result.provider == "identity"


def test_llm_parse_reads_json_and_rejects_partial():
    content = '{"lines": [{"i": 0, "text": "Halo"}, {"i": 1, "text": "Dunia"}]}'
    assert LLMTranslator._parse(content, 2) == ["Halo", "Dunia"]
    with pytest.raises(TranslationError):
        LLMTranslator._parse(content, 3)


def test_llm_parse_tolerates_code_fences():
    content = '```json\n{"lines": [{"i": 0, "text": "Halo"}]}\n```'
    assert LLMTranslator._parse(content, 1) == ["Halo"]


def test_build_translator_modes(settings):
    chain = build_translator(settings)
    assert chain.providers[-1].name == "identity"

    settings.translator = "identity"
    assert build_translator(settings).name == "identity"

    settings.translator = "llm"
    with pytest.raises(TranslationError):
        build_translator(settings)


def test_identity_is_passthrough():
    result = IdentityTranslator().translate(["a", "b"], "en", "id")
    assert result.texts == ["a", "b"]
