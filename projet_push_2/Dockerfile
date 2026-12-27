FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
ENV PYTHONPATH=/srv/src PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Le modèle est entraîné pendant la construction : l'image est utilisable sans autre étape.
RUN python src/fraude/prepare.py && python src/fraude/train.py && useradd app && mkdir -p var && chown -R app var
USER app
