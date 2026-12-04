from __future__ import annotations

import uvicorn

from mie.config import Settings


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        "mie.api.app:app",
        host=settings.host,
        port=settings.port,
        factory=False,
        reload=False,
    )


if __name__ == "__main__":
    main()
