"""rag_lab — entry point."""

import uvicorn


async def app(scope, receive, send):
    if scope["type"] == "http":
        body = b"Hello from rag_lab!"
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [[b"content-type", b"text/plain"]],
        })
        await send({"type": "http.response.body", "body": body})


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
