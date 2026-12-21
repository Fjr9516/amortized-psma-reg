# PSMAReg (Learn2Reg 2026) registration container, built from this package.
# Build from the repository root, with the release weights at docker/model.pt:
#   docker build -f docker/Dockerfile -t jrfu/psmareg_abakei:latest .
# Base image pinned to the torch version the models were trained and tested with.
FROM pytorch/pytorch:2.8.0-cuda12.9-cudnn9-runtime

WORKDIR /app

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt antspyx==0.6.3

COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY licenses licenses
COPY src src
RUN pip install --no-cache-dir --no-deps .

COPY docker/entrypoint.py /app/entrypoint.py
COPY docker/model.pt /app/model.pt

RUN mkdir -p /app/input /app/output && chmod -R 777 /app/output

# Challenge interface: fixed CT, fixed PET, moving CT, moving PET, output displacement field.
ENTRYPOINT ["python3", "-u", "/app/entrypoint.py"]
