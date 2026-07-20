"""
Registry of supported languages: ISO code, FLORES-200 code (needed by NLLB),
and display name. One place to add a language instead of five.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    iso: str
    flores: str
    name: str


SUPPORTED_LANGUAGES = [
    Language("en", "eng_Latn", "English"),
    Language("ur", "urd_Arab", "Urdu"),
    Language("es", "spa_Latn", "Spanish"),
    Language("fr", "fra_Latn", "French"),
    Language("de", "deu_Latn", "German"),
    Language("it", "ita_Latn", "Italian"),
    Language("pt", "por_Latn", "Portuguese"),
    Language("ru", "rus_Cyrl", "Russian"),
    Language("zh", "zho_Hans", "Chinese (Simplified)"),
    Language("ja", "jpn_Jpan", "Japanese"),
    Language("ko", "kor_Hang", "Korean"),
    Language("ar", "arb_Arab", "Arabic"),
    Language("hi", "hin_Deva", "Hindi"),
    Language("bn", "ben_Beng", "Bengali"),
    Language("tr", "tur_Latn", "Turkish"),
    Language("nl", "nld_Latn", "Dutch"),
    Language("pl", "pol_Latn", "Polish"),
    Language("sv", "swe_Latn", "Swedish"),
    Language("el", "ell_Grek", "Greek"),
    Language("he", "heb_Hebr", "Hebrew"),
    Language("th", "tha_Thai", "Thai"),
    Language("vi", "vie_Latn", "Vietnamese"),
    Language("id", "ind_Latn", "Indonesian"),
    Language("fa", "pes_Arab", "Persian"),
    Language("uk", "ukr_Cyrl", "Ukrainian"),
    Language("ro", "ron_Latn", "Romanian"),
]

_BY_ISO = {lang.iso: lang for lang in SUPPORTED_LANGUAGES}
_BY_FLORES = {lang.flores: lang for lang in SUPPORTED_LANGUAGES}


def get_by_iso(iso_code: str) -> Language:
    """Look up a language by its ISO 639-1 code. Raises KeyError if unsupported."""
    try:
        return _BY_ISO[iso_code]
    except KeyError:
        raise KeyError(
            f"Language code '{iso_code}' is not supported. "
            f"Supported codes: {sorted(_BY_ISO.keys())}"
        )


def get_by_flores(flores_code: str) -> Language:
    """Look up a language by its FLORES-200 code. Raises KeyError if unsupported."""
    try:
        return _BY_FLORES[flores_code]
    except KeyError:
        raise KeyError(f"FLORES code '{flores_code}' is not supported.")


def iso_to_flores(iso_code: str) -> str:
    return get_by_iso(iso_code).flores


def choices_for_ui() -> list[tuple[str, str]]:
    """Returns (iso_code, display_name) pairs, sorted by name, for dropdowns."""
    return sorted(((lang.iso, lang.name) for lang in SUPPORTED_LANGUAGES), key=lambda x: x[1])


def language_count() -> int:
    """Total number of supported languages, shown in the UI subtitle."""
    return len(SUPPORTED_LANGUAGES)
