# Reproducible offline Inspect AI run for the tool-use failure suite.
# Build and run (no API key):
#   docker build -t copilot-evals-inspect .
#   docker run --rm copilot-evals-inspect
FROM python:3.11-slim

WORKDIR /app

# Install base + Inspect AI extras first so layer caching stays useful.
COPY requirements.txt requirements-inspect.txt pyproject.toml README.md ./
COPY inspect_tool_use.py tool_use_inspect.py tool_use_calibrate.py \
     tool_use_checks.py tool_use_judge.py tool_use_score.py \
     tool_use_suite.jsonl ./

RUN pip install --no-cache-dir -r requirements-inspect.txt

# Default command: offline Inspect AI eval (mockllm + trajectory replay).
CMD ["python", "tool_use_inspect.py"]
