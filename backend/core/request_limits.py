from fastapi import HTTPException, Request


async def bounded_request(request: Request, limit: int, detail: str) -> Request:
    content_length = request.headers.get("content-length", "")
    if content_length.isdecimal() and (len(content_length) > 20 or int(content_length) > limit):
        raise HTTPException(413, detail)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, detail)
        body.extend(chunk)

    delivered = False

    async def receive():
        nonlocal delivered
        if delivered:
            return await request.receive()
        delivered = True
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    return Request(request.scope, receive=receive)
