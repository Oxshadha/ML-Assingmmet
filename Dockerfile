# One image, two processes: FastAPI (port 8000) and Streamlit (port 8501)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY .streamlit/ .streamlit/
# the Heli logo as the browser-tab icon, also before the app script runs
RUN cp app/assets/favicon.png "$(python -c 'import os, streamlit; print(os.path.dirname(streamlit.__file__))')/static/favicon.png"
COPY models/ models/
COPY reports/dashboard/ reports/dashboard/
COPY data/demo/ data/demo/

# run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
