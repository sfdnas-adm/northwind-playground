FROM python:3.10-slim-buster

WORKDIR /app

COPY requirements.txt ./
RUN pip install uv
RUN uv pip install --system --no-cache-dir -r requirements.txt

COPY interface.py .

CMD ["python", "interface.py"]
