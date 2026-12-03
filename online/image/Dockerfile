FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget git vim nano unzip zip p7zip-full build-essential \
    tmux ffmpeg libsndfile1 libgomp1 libsm6 libxext6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.7.2 /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy
RUN uv venv --python 3.11 /opt/conda/envs/agent

ENV VIRTUAL_ENV=/opt/conda/envs/agent
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
COPY requirements.txt /tmp/requirements.txt

RUN uv pip install --no-cache --python /opt/conda/envs/agent/bin/python \
        --index-url ${TORCH_INDEX} --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
        torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    && uv pip install --no-cache --python /opt/conda/envs/agent/bin/python -r /tmp/requirements.txt \
        --index-url https://pypi.org/simple --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match

RUN uv pip install --no-cache --python /opt/conda/envs/agent/bin/python \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

ENV NLTK_DATA=/usr/share/nltk_data
RUN /opt/conda/envs/agent/bin/python -m nltk.downloader -d ${NLTK_DATA} punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng vader_lexicon \
    && chmod -R a+rX ${NLTK_DATA}

RUN printf '#!/bin/sh\necho "pip is disabled: this sandbox has no network and no package index. Use the preinstalled packages; pretrained weights are in /hf." >&2\nexit 1\n' > /opt/conda/envs/agent/bin/pip \
    && chmod +x /opt/conda/envs/agent/bin/pip \
    && cp /opt/conda/envs/agent/bin/pip /opt/conda/envs/agent/bin/pip3 \
    && rm -f /usr/local/bin/uv \
    && chmod -R a+rX /opt/conda /opt/uv-python

RUN useradd -m nonroot && mkdir -p /home/submission /hf && chmod 777 /home/submission

ENV PATH=/opt/conda/envs/agent/bin:/opt/conda/bin:${PATH} \
    PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/hf TORCH_HOME=/hf/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl

WORKDIR /home
