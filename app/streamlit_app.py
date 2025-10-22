from __future__ import annotations

import io
from pathlib import Path
from typing import List
from uuid import uuid4

import streamlit as st

from src.captioning import CaptioningService
from src.config import IMAGE_DIR, ensure_directories, get_openai_api_key
from src.editing import EditingService, create_version
from src.embeddings import EmbeddingService
from src.search import SearchService, build_descriptor
from src.storage import ImageRecord, MetadataStore


def save_uploaded_image(file_obj: io.BytesIO, filename: str) -> Path:
    ensure_directories()
    image_id = uuid4().hex
    extension = Path(filename).suffix or ".png"
    target_path = IMAGE_DIR / f"{image_id}{extension}"
    with target_path.open("wb") as f:
        f.write(file_obj.getbuffer())
    return target_path


def render_gallery(records: List[ImageRecord], scores: dict[str, float] | None = None) -> None:
    if not records:
        st.info("Upload images to populate the library.")
        return
    cols = st.columns(3)
    for index, record in enumerate(records):
        column = cols[index % 3]
        with column:
            latest = record.latest_version()
            st.image(latest.file_path, caption=record.caption, use_column_width=True)
            extra = f"Uploaded: {record.uploaded_at} · Versions: {len(record.versions)}"
            if scores and record.image_id in scores:
                extra += f" · Relevance: {scores[record.image_id]:.2f}"
            st.caption(extra)
            if st.button("Edit", key=f"edit-{record.image_id}"):
                st.session_state["selected_image_id"] = record.image_id
                st.experimental_rerun()


def render_detail(record: ImageRecord, store: MetadataStore) -> None:
    st.header("Image Detail & Edit Mode")
    if st.button("Back to Library", key=f"back-{record.image_id}"):
        st.session_state["selected_image_id"] = None
        st.experimental_rerun()
        return
    latest = record.latest_version()
    st.image(latest.file_path, caption=f"Latest version ({latest.created_at})", use_column_width=True)

    with st.form(key=f"edit-form-{record.image_id}"):
        prompt = st.text_area("Describe the edit you want", height=120, key=f"prompt-{record.image_id}")
        submitted = st.form_submit_button("Apply Edit")

    if submitted:
        prompt_text = prompt.strip()
        if not prompt_text:
            st.warning("Enter an edit instruction before submitting.")
            return
        if get_openai_api_key() is None:
            st.error("Set the OPENAI_API_KEY environment variable before editing.")
            return
        try:
            service = EditingService()
            edit_result = service.apply_prompt(record, prompt_text)
            version = create_version(record, edit_result, prompt_text)
            updated = store.add_version(record.image_id, version)
        except Exception as exc:  # Broad to surface API / processing faults
            st.error(f"Failed to apply edit: {exc}")
            return
        else:
            try:
                embedding_service = EmbeddingService()
                descriptor = build_descriptor(updated)
                vector = embedding_service.embed(descriptor)
                store.update_embedding(updated.image_id, vector)
            except Exception as exc:
                st.warning(f"Edit applied but embedding refresh failed: {exc}")
            st.success("Edit applied successfully.")
            st.session_state["selected_image_id"] = updated.image_id
            st.experimental_rerun()
            return

    st.subheader("Version History")
    for version in reversed(record.versions):
        with st.expander(f"Version {version.version_id} · {version.created_at}"):
            st.image(version.file_path, use_column_width=True)
            if version.prompt:
                st.markdown(f"**Prompt:** {version.prompt}")
            if version.explanation:
                st.markdown(f"**Plan:** {version.explanation}")
            if version.operations:
                st.json(version.operations)
    return


def main() -> None:
    st.set_page_config(page_title="AI-Powered Image Editing Platform", layout="wide")
    st.title("AI-Powered Image Editing Platform")
    st.caption("Upload, edit, version, and search images with OpenAI support.")

    store = MetadataStore()
    records = store.list_images()

    if "selected_image_id" not in st.session_state:
        st.session_state["selected_image_id"] = None

    st.header("Upload a New Image")
    uploaded_file = st.file_uploader("Select an image", type=["png", "jpg", "jpeg", "webp"])

    embedding_service: EmbeddingService | None = None

    if uploaded_file is not None:
        if get_openai_api_key() is None:
            st.error("Set the OPENAI_API_KEY environment variable before uploading.")
        else:
            image_path = save_uploaded_image(uploaded_file, uploaded_file.name)
            try:
                service = CaptioningService()
                caption = service.generate_caption(image_path)
            except Exception as exc:  # Broad capture to surface API errors to the UI
                st.error(f"Failed to caption the image: {exc}")
                image_path.unlink(missing_ok=True)
            else:
                record = ImageRecord.create(
                    image_id=image_path.stem,
                    file_path=image_path,
                    original_filename=uploaded_file.name,
                    caption=caption,
                )
                store.add_image(record)
                if embedding_service is None:
                    embedding_service = EmbeddingService()
                descriptor = caption
                try:
                    vector = embedding_service.embed(descriptor)
                    store.update_embedding(record.image_id, vector)
                except Exception as exc:
                    st.warning(f"Image uploaded but embedding failed: {exc}")
                st.success("Image uploaded and captioned successfully.")
                records = store.list_images()

    st.header("Image Library")
    search_query = st.text_input("Search images", key="search-box", placeholder="e.g., sunset beach with palm trees")
    scores: dict[str, float] | None = None
    if search_query.strip():
        try:
            search_service = SearchService(store)
            results = search_service.search(search_query)
        except Exception as exc:
            st.error(f"Search failed: {exc}")
        else:
            if results:
                records = [item.record for item in results]
                scores = {item.record.image_id: item.score for item in results}
                st.caption(f"Showing {len(results)} result(s) for '{search_query}'.")
            else:
                records = []
                st.info("No images matched your search.")

    render_gallery(records, scores=scores)

    selected_id = st.session_state.get("selected_image_id")
    if selected_id:
        selected_record = next((item for item in records if item.image_id == selected_id), None)
        if selected_record is None:
            st.warning("Selected image is not available.")
        else:
            render_detail(selected_record, store)

    if not search_query.strip():
        st.caption("Tip: Use natural language search to find images by content or edit prompts.")


if __name__ == "__main__":
    main()
