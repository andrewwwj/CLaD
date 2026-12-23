# Ubuntu 20.04 + CUDA 12.1 (cuDNN8, devel)
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ARG CONDA_DIR=/opt/conda
ARG VENV_NAME=clad
ENV PATH=${CONDA_DIR}/bin:${PATH}

# 기본 런타임 및 Qt/xcb 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash curl wget ssh rsync git vim ca-certificates zip unzip \
    build-essential pkg-config cmake ninja-build \
    # GLVND & X11
    libglvnd0 libglvnd-dev libdbus-1-3 \
    libx11-6 libxext6 libxrender1 libxkbcommon0 \
    libx11-xcb1 libxcb1 libxcb-randr0 libxcb-shm0 libxcb-icccm4 \
    libxcb-keysyms1 libxcb-xfixes0 libxcb-image0 libxcb-shape0 libxcb-sync1 libxkbcommon-x11-0 \
    # Xvfb + Mesa(소프트웨어 GLX) + OSMesa(완전 소프트웨어 오프스크린)
    xvfb xauth x11-apps mesa-utils mesa-utils-extra libgl1-mesa-dri \
    libosmesa6 libosmesa6-dev \
    # (선택) OpenGL ES / EGL 헤더
    libgles2 libegl1 \
    && rm -rf /var/lib/apt/lists/*

# Miniconda
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p ${CONDA_DIR} && rm -f /tmp/miniconda.sh

ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# conda env
RUN conda update -y -n base -c defaults conda && \
    conda create -y -n ${VENV_NAME} python=3.10

# ***활성화 없이 바로 사용하도록 PATH 고정***
ENV VENV_DIR=${CONDA_DIR}/envs/${VENV_NAME}
ENV PATH=${VENV_DIR}/bin:${PATH}

# pip & PyTorch (CUDA 12.1)
ENV PIP_NO_CACHE_DIR=1 PIP_PREFER_BINARY=1
RUN python -m pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir --prefer-binary \
      torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 \
      --index-url https://download.pytorch.org/whl/cu121

RUN mkdir -p /usr/share/glvnd/egl_vendor.d
# MuJoCo / robosuite가 EGL 쓰도록
ENV MUJOCO_GL=egl
# (surfaceless가 가장 보편적으로 안전)
ENV EGL_PLATFORM=surfaceless

# 프로젝트 requirements
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --prefer-binary -r /tmp/requirements.txt

WORKDIR /workspace
