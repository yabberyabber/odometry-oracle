"""An MCP server over plain HTTP (the "streamable HTTP" transport, without streams or sessions)."""

import inspect
import json
import logging

from aiohttp import web

log = logging.getLogger("oracle.mcp")
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
KINDS = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array"}


class Server:
    def __init__(self, name, instructions):
        self.name, self.instructions, self.tools = name, instructions, {}

    def tool(self, read_only=True, **about):
        """Offers a function. Its docstring is the description, and ABOUT describes its arguments."""
        def add(function):
            properties, required = {}, []
            for name, p in inspect.signature(function).parameters.items():
                properties[name] = {"type": KINDS[p.annotation], "description": about[name]}
                if p.annotation is list:
                    properties[name]["items"] = {"type": "string"}
                if p.default is inspect.Parameter.empty:
                    required.append(name)
            self.tools[function.__name__] = function, {
                "name": function.__name__, "description": inspect.getdoc(function), "annotations": {"readOnlyHint": read_only, "destructiveHint": False},
                "inputSchema": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}
            return function
        return add

    async def call(self, params):
        function, about = self.tools.get(params.get("name"), (None, None))
        if not function:
            raise ValueError("There is no such tool.")
        try:
            given = params.get("arguments") or {}
            shape = about["inputSchema"]
            if wrong := set(given) - set(shape["properties"]):
                raise ValueError(f"Unknown arguments: {', '.join(sorted(wrong))}.")
            if missing := set(shape["required"]) - set(given):
                raise ValueError(f"Missing arguments: {', '.join(sorted(missing))}.")
            result = function(**given)
            if inspect.isawaitable(result):
                result = await result
            return {"content": [{"type": "text", "text": json.dumps(result, indent=1)}]}
        except (ValueError, KeyError, TypeError) as e:
            return {"content": [{"type": "text", "text": str(e.args[0] if e.args else e)}], "isError": True}
        except Exception:
            log.exception("tool %s failed", params.get("name"))
            return {"content": [{"type": "text", "text": "The tool failed. The server's log says why."}], "isError": True}

    async def answer(self, message):
        if not isinstance(message, dict) or "method" not in message:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "not a request"}}
        if "id" not in message:
            return None  # a notification
        method, params = message["method"], message.get("params") or {}
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            return {**reply, "result": {"protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                                        "serverInfo": {"name": self.name, "version": "1"}, "instructions": self.instructions}}
        if method == "ping":
            return {**reply, "result": {}}
        if method == "tools/list":
            return {**reply, "result": {"tools": [about for _, about in self.tools.values()]}}
        if method == "tools/call":
            try:
                return {**reply, "result": await self.call(params)}
            except ValueError as e:
                return {**reply, "error": {"code": -32602, "message": str(e)}}
        return {**reply, "error": {"code": -32601, "message": f"unknown method {method}"}}

    async def handle(self, request):
        if request.headers.get("Origin"):
            raise web.HTTPForbidden(text="not for web pages")
        try:
            message = await request.json()
        except ValueError:
            return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}, status=400)
        if isinstance(message, list):
            answers = [a for a in [await self.answer(m) for m in message] if a]
            return web.json_response(answers) if answers else web.Response(status=202)
        answer = await self.answer(message)
        return web.json_response(answer) if answer else web.Response(status=202)
