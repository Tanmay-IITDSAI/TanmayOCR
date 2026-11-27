# GPU image: Chandra runs inside the container (EHAR_CHANDRA_METHOD=hf). Needs an NVIDIA GPU with
# >= 24 GB memory and `docker run --gpus all`. Prepared by Tanmay Kumar Shrivastava.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/data/hf-cache EHAR_DATA_DIR=/data/jobs \
    EHAR_CHANDRA_METHOD=hf PORT=7860
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core wamerican \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt "chandra-ocr[hf]==0.3.0" "transformers>=5.2,<6" "accelerate>=1.11"
COPY common.py renderer.py chandra_wrapper.py transcribe.py config.yaml ./
COPY webapp ./webapp
RUN mkdir -p /data && chmod 777 /data
EXPOSE 7860
CMD ["sh", "-c", "uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT}"]
