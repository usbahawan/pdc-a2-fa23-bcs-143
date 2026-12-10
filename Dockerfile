# FA23-BCS-143 Food-101 classifier (FastAPI + PyTorch CPU)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/srv/model TORCH_THREADS=2
WORKDIR /srv

# CPU-only PyTorch keeps the image small; this layer is cached between Jenkins builds
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 torchvision==0.20.1
COPY app/requirements.txt /srv/app/requirements.txt
RUN pip install --no-cache-dir -r /srv/app/requirements.txt

COPY app/ /srv/app/
# model.pt + metrics.json are downloaded from the Kaggle run by Jenkins (kaggle kernels output)
COPY model/model.pt model/metrics.json /srv/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/accuracy',timeout=8)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
