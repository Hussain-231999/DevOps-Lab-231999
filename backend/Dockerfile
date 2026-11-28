FROM python:3.11-slim

WORKDIR /app

COPY ml/requirements.txt /app/ml/requirements.txt
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY ml/models/flight_delay_models.pkl /app/ml/models/flight_delay_models.pkl
COPY backend/app.py /app/backend/app.py

ENV MODEL_PATH=/app/ml/models/flight_delay_models.pkl
ENV PORT=5000
ENV PYTHONUNBUFFERED=1

EXPOSE 5000

CMD ["python", "/app/backend/app.py"]
