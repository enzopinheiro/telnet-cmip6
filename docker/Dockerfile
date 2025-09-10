FROM python:3.10
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel
ARG DEBIAN_FRONTEND=noninteractive

RUN apt update && apt install -y wget locate
ENV PATH /opt/conda/bin:$PATH

COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml
RUN conda init
ENV ESMFMKFILE=/opt/conda/envs/telnet/lib/esmf.mk

# COPY requirements.txt requirements.txt
# RUN python3 -m pip install -r requirements.txt

RUN echo 'alias python="python -W ignore"' >> ~/.bashrc
RUN echo "conda activate telnet" >> ~/.bashrc
ENV PATH /opt/conda/envs/telnet/bin:$PATH
ENV CONDA_DEFAULT_ENV telnet

SHELL ["conda", "run", "-n", "telnet", "/bin/bash", "-c"]

