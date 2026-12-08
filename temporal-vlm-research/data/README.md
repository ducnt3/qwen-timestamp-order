# data/

Nothing in here except this README and `.gitkeep` files is committed.

- `cache/` holds downloaded benchmark videos. They are third-party licensed: never commit, host or share them.
- `manifests/*.jsonl` holds the generated dataset manifests. They contain benchmark question text, so they are not redistributed. Each run records the manifest SHA-256, and `research-lab datasets prepare` regenerates the same file from the pinned upstream revision.

Set `RESEARCH_LAB_DATA=/big/disk` to move both directories off the repo disk.
