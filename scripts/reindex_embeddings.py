"""Regenerate embeddings for all images in the metadata store."""
from __future__ import annotations

import argparse
import sys

from src.search import SearchService
from src.storage import MetadataStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate embeddings for every stored image.")
    parser.parse_args(argv)
    store = MetadataStore()
    service = SearchService(store)
    updated = service.reindex_all()
    print(f"Reindexed {len(updated)} image(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
