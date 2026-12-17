# Native ARM64 / DGX Spark (GB10 sm_121) image for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
# Uses Mistral's vLLM fork with vLLM's official aarch64 precompiled wheel + SM12x MXFP4 patch.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04

ARG MISTRAL_VLLM_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG MISTRAL_VLLM_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG VLLM_PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT=${VLLM_PRECOMPILED_COMMIT}

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-pip git curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /opt/nemochonk/Mistral5-NemoChonk-Preview
RUN git init \
    && git remote add origin "${MISTRAL_VLLM_REPO}" \
    && git fetch --depth 1 origin "${MISTRAL_VLLM_COMMIT}" \
    && git checkout FETCH_HEAD

COPY patches/ /tmp/patches/
RUN for p in /tmp/patches/*.patch; do git apply "$p"; done && rm -rf /tmp/patches

RUN uv pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/build/cuda.txt \
    && uv pip install --extra-index-url https://download.pytorch.org/whl/cu130 --no-build-isolation -e . \
    && uv pip install --no-deps runai-model-streamer humanize

EXPOSE 8888
ENTRYPOINT ["vllm"]
