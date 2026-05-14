"""Search box component — text query or image upload."""

from PIL import Image
import streamlit as st


def render_search_box() -> tuple[str, str | Image.Image | None]:
    """Render mode tabs + input widget.

    Returns:
        (mode, query) where mode is "text" or "image" and query is the
        text string or PIL Image, or None if nothing submitted yet.
    """
    tab_text, tab_image = st.tabs(["Text search", "Image search"])

    with tab_text:
        with st.form("text_form", clear_on_submit=False):
            text = st.text_input(
                "Describe what you're looking for",
                placeholder="e.g. a red car on a street",
            )
            submitted = st.form_submit_button("Search", use_container_width=True)
        if submitted and text.strip():
            return "text", text.strip()

    with tab_image:
        uploaded = st.file_uploader(
            "Upload a query image", type=["jpg", "jpeg", "png", "webp"]
        )
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Query image", width=200)
            if st.button("Search with this image", use_container_width=True):
                return "image", image

    return "text", None
