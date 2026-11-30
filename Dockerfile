FROM python:3.11-slim


RUN apt-get update && apt-get install -y --no-install-recommends \
    fluidsynth ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /app


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# basic-pitch本体だけを入れる（TensorFlowを引き込ませない）
RUN pip install --no-cache-dir --no-deps basic-pitch


# 確認：読み込めるか、どのモデルが選ばれるか（ビルドのログに出る）
RUN python -c "from basic_pitch import ICASSP_2022_MODEL_PATH; print('MODEL:', ICASSP_2022_MODEL_PATH)"
RUN pip list | grep -i -E "tensorflow|onnxruntime|tflite" || true


RUN curl -L -o /app/MuseScore_General.sf3 \
    https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3


COPY . .


ENV SOUNDFONT_PATH=/app/MuseScore_General.sf3


CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]