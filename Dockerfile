FROM node:22-bookworm-slim AS frontend-build

WORKDIR /build/frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/hydra-db/hydradb:0.5.0

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 libxcb1 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir .

COPY --from=frontend-build /build/frontend/dist /app/frontend/dist
COPY deploy/render-start.sh /app/render-start.sh
RUN sed -i 's/\r$//' /app/render-start.sh \
    && chmod 755 /app/render-start.sh

ENV PATH="/opt/venv/bin:${PATH}"
ENV CONTRACTGRAPH_FRONTEND_DIR=/app/frontend/dist
EXPOSE 10000
USER 10001:10001
ENTRYPOINT ["/app/render-start.sh"]
