"""Ключи слов для сверки. На экране текст остаётся таким, каким его выдала модель."""
from functools import lru_cache
from pathlib import Path
import json

Spelling = Path(__file__).resolve().parents[1] / "models" / "whisper" / "normalizer.json"
Same = {"cause": "because", "'cause": "because", "ok": "okay", "yep": "yeah", "til": "till", "y": "why"}


@lru_cache(maxsize=1)
def English():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    Spellings = {}
    if Spelling.is_file():
        Spellings = json.loads(Spelling.read_text(encoding="utf-8"))
    return EnglishTextNormalizer(Spellings)


@lru_cache(maxsize=20000)
def Key(Word):
    """Запись слова по правилам Whisper. У ten и 10 один ключ, it's раскрывается в it is, um и uh пропускаются."""
    Word = Word.lower().replace("’", "'")
    Parts = English()(Same.get(Word, Word)).split()
    return tuple(Same.get(Part, Part) for Part in Parts)


def Line(Words):
    """Слова для браузера: текст, первый кадр, последний кадр, ключ."""
    return [[Text.lower(), First, Last, " ".join(Key(Text))] for Text, First, Last in Words]
