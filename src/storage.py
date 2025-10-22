"""Utility layer for persisting image metadata in JSON."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import METADATA_PATH, ensure_directories


def _utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


@dataclass
class ImageVersion:
    version_id: str
    file_path: str
    created_at: str
    prompt: Optional[str]
    operations: List[Dict[str, Any]]
    explanation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version_id": self.version_id,
            "file_path": self.file_path,
            "created_at": self.created_at,
            "prompt": self.prompt,
            "operations": self.operations,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ImageVersion":
        return cls(
            version_id=payload["version_id"],
            file_path=payload["file_path"],
            created_at=payload["created_at"],
            prompt=payload.get("prompt"),
            operations=payload.get("operations", []),
            explanation=payload.get("explanation"),
        )


@dataclass
class ImageRecord:
    image_id: str
    original_filename: str
    caption: str
    uploaded_at: str
    versions: List[ImageVersion] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "original_filename": self.original_filename,
            "caption": self.caption,
            "uploaded_at": self.uploaded_at,
            "versions": [version.to_dict() for version in self.versions],
            "embedding": self.embedding,
        }

    def latest_version(self) -> ImageVersion:
        return self.versions[-1]

    @classmethod
    def create(cls, image_id: str, file_path: Path, original_filename: str, caption: str) -> "ImageRecord":
        timestamp = _utc_now()
        initial_version = ImageVersion(
            version_id="original",
            file_path=str(file_path.as_posix()),
            created_at=timestamp,
            prompt=None,
            operations=[{"name": "original"}],
            explanation="Initial upload",
        )
        return cls(
            image_id=image_id,
            original_filename=original_filename,
            caption=caption,
            uploaded_at=timestamp,
            versions=[initial_version],
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ImageRecord":
        versions_payload = payload.get("versions", [])
        versions = [ImageVersion.from_dict(item) for item in versions_payload]
        # Fallback for legacy records without version history
        if not versions and "file_path" in payload:
            versions = [
                ImageVersion(
                    version_id="original",
                    file_path=payload["file_path"],
                    created_at=payload.get("uploaded_at", _utc_now()),
                    prompt=None,
                    operations=[{"name": "original"}],
                    explanation="Imported from legacy metadata",
                )
            ]
        embedding_payload = payload.get("embedding")
        if isinstance(embedding_payload, list):
            embedding = [float(value) for value in embedding_payload]
        else:
            embedding = None
        return cls(
            image_id=payload["image_id"],
            original_filename=payload.get("original_filename", ""),
            caption=payload.get("caption", ""),
            uploaded_at=payload.get("uploaded_at", _utc_now()),
            versions=versions,
            embedding=embedding,
        )


class MetadataStore:
    def __init__(self, path: Path = METADATA_PATH) -> None:
        ensure_directories()
        self._path = path
        if not self._path.exists():
            self._write_json({"images": []})

    def _read_json(self) -> Dict[str, Any]:
        with self._path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _write_json(self, payload: Dict[str, Any]) -> None:
        with self._path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def add_image(self, record: ImageRecord) -> None:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        images.append(record.to_dict())
        data["images"] = images
        self._write_json(data)

    def list_images(self) -> List[ImageRecord]:
        data = self._read_json()
        return [ImageRecord.from_dict(item) for item in data.get("images", [])]

    def get_image(self, image_id: str) -> Optional[ImageRecord]:
        for record in self.list_images():
            if record.image_id == image_id:
                return record
        return None

    def add_version(self, image_id: str, version: ImageVersion) -> ImageRecord:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        for index, payload in enumerate(images):
            if payload.get("image_id") == image_id:
                versions = payload.setdefault("versions", [])
                versions.append(version.to_dict())
                images[index] = payload
                data["images"] = images
                self._write_json(data)
                return ImageRecord.from_dict(payload)
        raise KeyError(f"Image with id {image_id} not found")

    def update_embedding(self, image_id: str, embedding: List[float]) -> ImageRecord:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        for index, payload in enumerate(images):
            if payload.get("image_id") == image_id:
                payload["embedding"] = embedding
                images[index] = payload
                data["images"] = images
                self._write_json(data)
                return ImageRecord.from_dict(payload)
        raise KeyError(f"Image with id {image_id} not found")
