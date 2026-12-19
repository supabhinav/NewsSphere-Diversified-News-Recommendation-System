FROM python:3.10-slim

# Hugging Face Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
# The CPU-only build of PyTorch is much smaller. Its other packages come
# from PyPI.
RUN pip install --no-cache-dir torch==2.14.1+cpu \
        --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

ENV PYTHONUNBUFFERED=1 \
    NEWSSPHERE_WARM_UP=1 \
    OMP_NUM_THREADS=2

EXPOSE 7860

# One process, so the data is loaded once and live news is refreshed by
# one background thread.
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "120", \
     "--bind", "0.0.0.0:7860", "backend.app:app"]
