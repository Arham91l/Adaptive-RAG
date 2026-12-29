import asyncio, os, sys
from pathlib import Path
from mcp import Client, StdioServerParameters

server = StdioServerParameters(command=sys.executable,
    args=[str(Path(__file__).parent / "server.py")], env=dict(os.environ))

async def main():
    async with Client(server, read_timeout_seconds=600) as client:
        print([t.name for t in (await client.list_tools()).tools])
        for name, args in [("search", {"query": "background tasks", "strategy": "bm25", "k": 3}),
                           ("ask", {"question": "How do I run tasks after returning a response?"})]:
            res = await client.call_tool(name, args)
            print(f"\n--- {name} (error={res.is_error}) ---")
            print("\n".join(c.text for c in res.content)[:1500])

asyncio.run(main())
