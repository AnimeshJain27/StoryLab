FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    STORYLAB_DEVICE=cpu STORYLAB_BUNDLE=/model

WORKDIR /srv/storylab
COPY requirements-app.lock requirements-cpu.lock ./
RUN python -m pip install --no-cache-dir --no-deps -r requirements-app.lock -r requirements-cpu.lock \
    && python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
    && python -m pip check

COPY app app
COPY src src
COPY scripts/export_bundle.py scripts/export_bundle.py
USER 65532:65532
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
