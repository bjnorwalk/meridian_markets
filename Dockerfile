FROM python:3.12-slim

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir numpy pandas

COPY backend /app/backend
COPY frontend /app/frontend

ENV HOST=0.0.0.0
ENV PORT=5000
ENV REGIME_DB_PATH=/app/backend/data/regime_terminal.db

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '5000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/health')"

CMD ["python", "backend/server.py"]
