from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image

from src.captioning import CaptioningService
from src.config import IMAGE_DIR, ensure_directories
from src.editing import EditingService, create_version
from src.embeddings import EmbeddingService
from src.search import SearchService
from src.storage import ImageRecord, MetadataStore


def main() -> None:
    ensure_directories()
    smoke_dir = IMAGE_DIR / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    base_image_path = smoke_dir / "smoketest.png"

    # Generate a basic test image.
    image = Image.new("RGB", (256, 256), color=(64, 128, 192))
    image.save(base_image_path)

    caption_service = CaptioningService()
    caption = caption_service.generate_caption(base_image_path)
    print(f"Caption: {caption}")

    metadata_path = Path("data/metadata_smoketest.json")
    store = MetadataStore(path=metadata_path)

    record = ImageRecord.create(
        image_id=base_image_path.stem,
        file_path=base_image_path,
        original_filename=base_image_path.name,
        caption=caption,
    )
    store.add_image(record)

    edit_prompt = "Convert the image to grayscale"
    editing_service = EditingService()
    plan = editing_service.plan_operations(record, edit_prompt)
    print(f"Plan: {json.dumps(plan)}")

    new_version_path = None
    if plan.get("operations"):
        result = editing_service.apply_prompt(record, edit_prompt)
        version = create_version(record, result, edit_prompt)
        store.add_version(record.image_id, version)
        new_version_path = Path(version.file_path)
        print(f"Generated version at: {new_version_path}")
    else:
        print("No operations produced; skipping edit application.")

    embedding_service = EmbeddingService()
    vector_sample = embedding_service.embed("test search query")
    print(f"Embedding length: {len(vector_sample)}")

    search_service = SearchService(store, embedding_service=embedding_service)
    search_results = search_service.search("grayscale image", top_k=1)
    print("Search results:", [(item.record.image_id, round(item.score, 4)) for item in search_results])

    # Cleanup artifacts
    base_image_path.unlink(missing_ok=True)
    if new_version_path is not None:
        new_version_path.unlink(missing_ok=True)
    if metadata_path.exists():
        metadata_path.unlink()
    if smoke_dir.exists():
        try:
            smoke_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
