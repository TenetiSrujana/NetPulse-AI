FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the data and models at image build time (no API key needed for these steps)
RUN python -m netpulse.generate_data && python -m netpulse.pipeline
ENV GEMINI_MODEL=gemini-3.5-flash-lite
EXPOSE 8000
# Pass the key at run time:  docker run -p 8000:8000 -e GEMINI_API_KEY=... netpulse-ai
CMD ["sh", "-c", "python -m netpulse.rag && uvicorn netpulse.api:app --host 0.0.0.0 --port 8000"]
