FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home appuser

COPY frontend/ ./frontend/
COPY .streamlit/config.toml ./.streamlit/config.toml
USER appuser
EXPOSE 8501
CMD ["sh", "-c", "exec python -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
