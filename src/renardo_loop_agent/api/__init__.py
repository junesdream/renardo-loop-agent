"""FastAPI layer (v2): the same session functions as the Streamlit app, as a JSON API.

Design: docs/v2/api.md. Start with
`uv run uvicorn renardo_loop_agent.api.app:app --workers 1` (one worker: there is one Renardo /
SuperCollider runtime per process).
"""
