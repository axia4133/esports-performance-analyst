FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m analyst && mkdir artifacts && chown analyst artifacts
COPY riftinsight riftinsight
COPY static static
USER analyst
EXPOSE 8000
CMD ["uvicorn","riftinsight.app:app","--host","0.0.0.0","--port","8000"]
