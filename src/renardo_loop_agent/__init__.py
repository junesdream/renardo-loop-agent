"""Renardo loop agent.

.env is loaded here, before any submodule imports LangChain: langsmith reads LANGSMITH_TRACING /
LANGSMITH_API_KEY once and caches them, so they must be in the environment first. Variables that
are already set (e.g. by tests) win over .env.
"""

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    print("Hello from renardo-loop-agent!")
