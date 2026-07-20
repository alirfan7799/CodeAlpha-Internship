"""
Streamlit UI for the translation tool.
Run with: streamlit run streamlit_app.py
"""

import streamlit as st

from languages import choices_for_ui, language_count
from translator import TranslationError, get_translator

st.set_page_config(page_title="Language Translation Tool", page_icon="🌐", layout="centered")

LANGUAGE_CHOICES = choices_for_ui()
LANGUAGE_NAMES = [name for _, name in LANGUAGE_CHOICES]
NAME_TO_CODE = {name: code for code, name in LANGUAGE_CHOICES}
CODE_TO_NAME = {code: name for code, name in LANGUAGE_CHOICES}

if "source_lang_name" not in st.session_state:
    st.session_state.source_lang_name = CODE_TO_NAME.get("en", LANGUAGE_NAMES[0])
if "target_lang_name" not in st.session_state:
    st.session_state.target_lang_name = CODE_TO_NAME.get("ur", LANGUAGE_NAMES[-1])
if "result" not in st.session_state:
    st.session_state.result = None

st.title("🌐 Language Translation Tool")
st.caption(f"Self-hosted neural machine translation — supporting {language_count()} languages.")

with st.sidebar:
    st.subheader("Settings")
    st.caption("Model: facebook/nllb-200-distilled-600M")

col1, col2, col3 = st.columns([5, 1, 5])

with col1:
    source_name = st.selectbox(
        "Source language", LANGUAGE_NAMES,
        index=LANGUAGE_NAMES.index(st.session_state.source_lang_name),
        key="source_select",
    )

with col2:
    st.write("")
    st.write("")
    if st.button("⇄", help="Swap languages", use_container_width=True):
        st.session_state.source_lang_name, st.session_state.target_lang_name = (
            st.session_state.target_lang_name,
            st.session_state.source_lang_name,
        )
        st.rerun()

with col3:
    target_name = st.selectbox(
        "Target language", LANGUAGE_NAMES,
        index=LANGUAGE_NAMES.index(st.session_state.target_lang_name),
        key="target_select",
    )

st.session_state.source_lang_name = source_name
st.session_state.target_lang_name = target_name

input_text = st.text_area(
    "Text to translate", height=150, max_chars=2000, placeholder="Start typing…", key="input_text"
)

source_code = NAME_TO_CODE[source_name]

translate_clicked = st.button("Translate", type="primary", use_container_width=True)

if translate_clicked:
    if not input_text.strip():
        st.warning("Enter some text first.")
    else:
        target_code = NAME_TO_CODE[target_name]
        translator = get_translator()
        with st.spinner("Translating..."):
            try:
                st.session_state.result = translator.translate(input_text, source_code, target_code)
            except TranslationError as exc:
                st.session_state.result = None
                st.error(str(exc))

if st.session_state.result:
    result = st.session_state.result
    st.text_area("Translation", value=result.translated_text, height=150, disabled=True)

    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            "Copy as .txt", data=result.translated_text, file_name="translation.txt", use_container_width=True
        )
    with b2:
        st.caption(f"{len(result.translated_text)} characters")
