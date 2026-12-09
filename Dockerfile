FROM python:3.11-slim


RUN apt-get update && apt-get install -y --no-install-recommends \
    fluidsynth ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /app


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# basic-pitch本体だけを入れる（TensorFlowを引き込ませない）
RUN pip install --no-cache-dir --no-deps basic-pitch

ENV NUMBA_CACHE_DIR=/app/.numba_cache
RUN python -c "import numpy as np, soundfile as sf; sf.write('/tmp/w.wav', (0.3*np.sin(2*np.pi*440*np.arange(44100)/22050)).astype('float32'), 22050); from basic_pitch.inference import predict; from basic_pitch import ICASSP_2022_MODEL_PATH; predict('/tmp/w.wav', ICASSP_2022_MODEL_PATH); print('warm-up done')"

# 確認：読み込めるか、どのモデルが選ばれるか（ビルドのログに出る）
RUN python -c "from basic_pitch import ICASSP_2022_MODEL_PATH; print('MODEL:', ICASSP_2022_MODEL_PATH)"
RUN pip list | grep -i -E "tensorflow|onnxruntime|tflite" || true


RUN curl -L -o /app/MuseScore_General.sf3 \
    https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3


COPY . .


ENV SOUNDFONT_PATH=/app/MuseScore_General.sf3


CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]