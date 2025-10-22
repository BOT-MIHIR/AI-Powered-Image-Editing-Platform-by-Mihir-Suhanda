"""CLI helper to experiment with the editing prompt interpreter."""
from __future__ import annotations

import argparse
import json
import sys

from src.editing import EditingService
from src.storage import MetadataStore


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview the edit plan generated for a prompt.")
    parser.add_argument("image_id", nargs="?", help="ID of the image to target")
    parser.add_argument("prompt", nargs="?", help="Natural language edit instruction")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List image IDs and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    store = MetadataStore()
    if args.list:
        print("Available image IDs:")
        for record in store.list_images():
            print(f"- {record.image_id}: {record.caption}")
        return 0

    if args.image_id is None or args.prompt is None:
        print("Provide both image_id and prompt, or pass --list to inspect available images.", file=sys.stderr)
        return 1

    record = store.get_image(args.image_id)
    if record is None:
        print(f"No image found with id {args.image_id}", file=sys.stderr)
        return 1

    service = EditingService()
    plan = service.plan_operations(record, args.prompt)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
