"""Evaluation of the agent: run the real graph headless per model on fixed cases, measure
deterministic metrics, judge with DeepEval GEval and write docs/evaluation_report.md.

Run: uv run python -m renardo_loop_agent.evaluation --models <ids> --cases N --repeats R --judge <id> [--smoke]
"""
