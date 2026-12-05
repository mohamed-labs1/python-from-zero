# Build from the repository's top folder, so the lessons can be copied in:
#   docker build -f projects/p12/Dockerfile -t ask-the-course .
#   docker run --rm -p 8000:8000 ask-the-course
# To answer with Claude, pass your key through from your own environment:
#   docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY ask-the-course
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    LESSONS_DIR=/app/lessons DATABASE_URL=sqlite:////app/data/assistant.db

WORKDIR /app
COPY projects/p12/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY course/lessons ./lessons
COPY projects/p12/assistant ./assistant

RUN useradd --create-home appuser && mkdir -p /app/data && chown appuser /app/data
USER appuser

EXPOSE 8000
CMD ["uvicorn", "assistant.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
