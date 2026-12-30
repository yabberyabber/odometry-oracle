FROM python:3.13-slim-bookworm
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -u 1000 oracle && mkdir /data && chown oracle /data
USER oracle
VOLUME /data
CMD ["python", "-u", "main.py"]
