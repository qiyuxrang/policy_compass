FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY policy_compass ./policy_compass
COPY run.py .
CMD ["uvicorn", "policy_compass.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
