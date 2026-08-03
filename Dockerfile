FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Serves the Gradio interface at / and the API endpoints on the same origin.
# For a service-only image, substitute: CMD ["uvicorn", "autograde.api:app", ...]
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
