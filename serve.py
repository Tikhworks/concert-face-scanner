import asyncio
import os
import threading

import uvicorn

from app import app, db, public_app


def _warmup_index():
    try:
        videos = db.list_videos()
        if videos:
            db.get_video_embedding_index(videos[0]["id"])
    except Exception:
        pass


async def serve_both():
    threading.Thread(target=_warmup_index, daemon=True).start()

    host = os.getenv("CONCERT_HOST", "127.0.0.1")
    admin_port = int(os.getenv("ADMIN_PORT", "8765"))
    public_port = int(os.getenv("PUBLIC_PORT", "8766"))

    admin_cfg = uvicorn.Config(
        app=app,
        host=host,
        port=admin_port,
        log_level="info",
    )
    public_cfg = uvicorn.Config(
        app=public_app,
        host=host,
        port=public_port,
        log_level="info",
    )
    await asyncio.gather(
        uvicorn.Server(admin_cfg).serve(),
        uvicorn.Server(public_cfg).serve(),
    )


if __name__ == "__main__":
    asyncio.run(serve_both())
