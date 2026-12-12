# syntax=docker/dockerfile:1.7
# STBLarge on a DGX Spark (GB10, arm64, CUDA 13). See docs/docker.md.
# Build: docker build -t stblarge:spark .
ARG CUDA_VERSION=13.0.3

# ---- build: Python deps, engine library, converters, editable package
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
# sm_121: DGX Spark (GB10). No GPU is visible during docker build, so it is set here.
ARG ARCH=sm_121
ARG MAX_JOBS=8
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends g++ make python3 python3-venv
WORKDIR /opt/stblarge

# Layer 1: Python runtime dependencies (cached independently of C++/Python source edits)
# pillow: pure-Python image decoding/resizing for DeepSeek-V4.1 vision (zero PyTorch)
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "setuptools>=64" wheel "pillow>=12.3.0" -r requirements.txt

# Layer 2: Native CUDA/C++ engine and converters (cached across serve.py/cli.py edits)
COPY stbl/Makefile stbl/gen_models.sh stbl/*.cu stbl/*.cpp stbl/*.h stbl/*.cuh ./stbl/
COPY stbl/core ./stbl/core
COPY stbl/ops ./stbl/ops
COPY stbl/models ./stbl/models
# The library links libcuda; at build time that is the toolkit's stub, at run time the driver's.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN make -C stbl -j"${MAX_JOBS}" ARCH="${ARCH}" libstbl.so entconv f12conv f12resconv entxconv

# Layer 3: Python sources, bundled Engram metadata, and package entry point
COPY stbl/*.py ./stbl/
COPY stbl/meta ./stbl/meta
COPY pyproject.toml README.md ./
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps --no-build-isolation -e .
ARG DEPS_HASH=unknown
ARG GIT_SHA=unknown
RUN printf 'git_sha=%s\ncuda_version=%s\narch=%s\ndeps_hash=%s\n' \
      "${GIT_SHA}" "${CUDA_VERSION}" "${ARCH}" "${DEPS_HASH}" > /opt/stblarge/BUILD-INFO \
    && nvcc --version >> /opt/stblarge/BUILD-INFO

# ---- run: no compiler; the CUDA runtime is linked into libstbl.so, the driver comes from the host
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04 AS runtime
ARG CUDA_VERSION=13.0.3
ARG ARCH=sm_121
ARG HOST_UID=1000
ARG HOST_GID=1000
# make: stblarge checks the converters are built before it converts (they are, so it compiles nothing).
# git: the converters record the source version (none in the image: "unknown").
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends python3 make git
# Copy cuBLAS runtime shared libraries from build stage for pure-CUDA vision encoder (ViT + Aligner)
COPY --from=build /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/libcublasLt.so.13* /usr/local/cuda/lib64/
RUN ldconfig
COPY --from=build /opt/stblarge /opt/stblarge
COPY --from=build /opt/venv /opt/venv
# Run with --user "$(id -u):$(id -g)" so that files written to the mounts stay yours.
RUN mkdir -p /home/stbl/.cache/stblarge/slots /home/stbl/.local/state/stblarge /home/stbl/models \
    && chown -R "${HOST_UID}:${HOST_GID}" /home/stbl \
    && chmod -R 1777 /home/stbl
ARG DEPS_HASH=unknown
ARG GIT_SHA=unknown
LABEL stblarge.cuda_version="${CUDA_VERSION}" \
      stblarge.cuda_arch="${ARCH}" \
      stblarge.deps_hash="${DEPS_HASH}" \
      stblarge.git_sha="${GIT_SHA}"
ENV HOME=/home/stbl \
    PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1
USER ${HOST_UID}:${HOST_GID}
WORKDIR /home/stbl
EXPOSE 8008
ENTRYPOINT ["stblarge"]
CMD ["--help"]
