FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
ENV DATA_DIR=data/sample HOST=0.0.0.0 PYTHONUNBUFFERED=1

# Made-up data, because the Kaggle rules do not allow sharing the real files.
RUN python make_sample.py && python load.py && python features.py
RUN python train.py --final --learning-rate 0.03 --rounds 400

EXPOSE 8000
CMD ["python", "api.py"]