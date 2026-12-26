# Ensemble-Based Event Camera Place Recognition Under Varying Illumination (RA-L 2026)
# Replication image: Python 3.10 with the versions of pixi.toml, PyTorch 2.5.1 built for CUDA 11.8.
#
# Build:
#   docker build -t eventvpr:demo .
#
# 1) Consistency check of the authors' tracked result files (CPU, no data, about 10 s):
#   docker run --rm --init eventvpr:demo
#
# 2) The README commands on the authors' sample set, NSAVP (GPU, 0.5 GB of data, 0.1 GB of weights):
#   docker/fetch_data.sh sample <data>
#   docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v <data>:/data -v <work>:/work \
#     eventvpr:demo docker/run_demo.sh sample
#
# 3) Table I, day-night Brisbane: complete sunset1 -> night pair (GPU, 7.1 GB of data, 1.7 GB of weights):
#   docker/fetch_data.sh full <data>
#   docker run ... (as in 2) docker/run_demo.sh full
#   docker run ... (as in 2) docker/run_demo.sh colour    # then: the frames as step 1 of the README saves them
#
# The weights of CosPlace, MegaLoc and NetVLAD are downloaded on first use into <work>/torch.
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl git libglib2.0-0 wget \
 && rm -rf /var/lib/apt/lists/*

# Another package index can be given with --build-arg PIP_INDEX_URL=...
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST=
RUN pip install --no-cache-dir \
      einops==0.8.1 gdown==5.2.0 geopy==2.4.1 h5py==3.13.0 loguru==0.7.3 matplotlib==3.10.3 \
      networkx==3.4.2 numba==0.61.2 numpy==1.24.4 opencv-python-headless==4.11.0.86 pandas==2.2.3 \
      plotly==6.1.2 pyarrow==20.0.0 pynmea2==1.19.0 pyproj==3.7.1 requests==2.32.3 scikit-learn==1.6.1 \
      scipy==1.10.1 seaborn==0.13.2 sympy==1.13.1 tqdm==4.67.1 typing-extensions==4.14.0
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu118 \
      torch==2.5.1 torchvision==0.20.1
# Not in pixi.toml, but the MegaLoc hub repository now needs them.
RUN pip install --no-cache-dir huggingface_hub==0.34.4 safetensors==0.6.2

RUN useradd --create-home --uid 1000 demo && mkdir -p /work /data && chmod 777 /work /data
# The authors' per-ensemble results behind Table I and Fig. 3: removed from the tree in January 2026, still in the history.
RUN mkdir -p /opt/history \
 && curl -fsSL --retry 5 -o /opt/history/ensembles.csv \
      https://raw.githubusercontent.com/theresejoseph/ensemble_event_vpr_bench/605d820/hpc/ablate_ensemble_combination_additionalResults.csv

COPY . /opt/ensemble_event_vpr_bench
RUN chmod -R a+rX /opt/ensemble_event_vpr_bench && chmod a+x /opt/ensemble_event_vpr_bench/docker/*.sh

ENV APP_DIR=/opt/ensemble_event_vpr_bench WORK_DIR=/work DATA_DIR=/data MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /opt/ensemble_event_vpr_bench
USER demo
CMD ["docker/run_demo.sh", "results"]
