# Stage 1: Compile PyO3 Rust native extension wheel (`apexquant_rs`)
FROM python:3.12-slim AS rust-builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential ca-certificates && \
    rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --default-toolchain stable --profile minimal && \
    pip install --no-cache-dir "maturin>=1.7,<2.0"

COPY rust/apexquant_rs /build/rust/apexquant_rs

RUN maturin build --release --locked --interpreter python3 --manifest-path /build/rust/apexquant_rs/Cargo.toml -o /wheels

# Stage 2: Minimal Python 3.12 production runtime with prebuilt `apexquant_rs` wheel
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
COPY --from=rust-builder /wheels/*.whl /wheels/
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps /wheels/*.whl && \
    rm -rf /wheels

COPY . .

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src:/app
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/api/research/overview" || exit 1

CMD ["sh", "-c", "uvicorn indian_equity_agent.web.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
