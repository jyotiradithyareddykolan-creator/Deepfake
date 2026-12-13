# Optional: the app runs natively too (see README). CPU-only image.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY omnimedia ./omnimedia
COPY web ./web
COPY artifacts ./artifacts
COPY reports ./reports

# Pre-fetch the pretrained backbones so the container starts offline.
RUN python -c "from omnimedia.pipeline import Pipeline; Pipeline().warm_up()"

ENV OMNI_VAR_DIR=/data
VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "omnimedia.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
