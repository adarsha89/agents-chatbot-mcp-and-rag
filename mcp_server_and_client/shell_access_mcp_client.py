# Use this agent to access tool that calls claude agents through shell
import os

import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

claude_client = MultiServerMCPClient({"claude_stdio_client": {
        "command": sys.executable,
        "args": [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shell_access_mcp_server.py')],
        "transport": "stdio"
    },
    # shell_access_mcp_server.py only serves stdio (mcp.run()), so nothing listens on
    # localhost:8765. Re-add an HTTP entry only if you start the server with
    # transport="streamable-http" — and don't keep both, or the tool names collide.
})



