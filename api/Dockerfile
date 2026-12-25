# For a Hugging Face Docker Space (free CPU). Build from the repo root:
#   docker build -f api/Dockerfile -t claimcheck-api .
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
RUN useradd -m -u 1000 user
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --frozen --no-dev --extra serve --extra llm
COPY api api
COPY config config
COPY results/*.json results/
# The exported model: tokenizer.json, calibration.json and model.int8.onnx
COPY store/models/claimcheck store/models/claimcheck
RUN chown -R user store
USER user
ENV PATH=/app/.venv/bin:$PATH
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
