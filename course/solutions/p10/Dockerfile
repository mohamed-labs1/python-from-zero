# A small official image with Python 3.12 already installed.
FROM python:3.12-slim

# Don't write .pyc files, and print logs straight away instead of buffering them.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

# Install the dependencies first: Docker caches this layer and only redoes it
# when requirements.txt changes, so rebuilding after a code change is fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shortener ./shortener

# Never run a service as root: if someone breaks in, they get as little power as possible.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "shortener.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
