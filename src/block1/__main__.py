from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "block1.api:app",
        host=os.environ.get("BLOCK1_HOST", "127.0.0.1"),
        port=int(os.environ.get("BLOCK1_PORT", "8080")),
    )


if __name__ == "__main__":
    main()
