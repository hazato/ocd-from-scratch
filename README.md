# OCR 2026: YOLO26 + Transformer CTC

## Cai dat
1. Cai torch + torchvision (ban CUDA) theo https://pytorch.org
2. pip install -r requirements.txt

## Du lieu
Tai ICDAR2003, dat thu muc SceneTrialTrain/ (co words.xml) canh serve.py.

## Chay
python prepare_data.py SceneTrialTrain
python train_det.py yolo26s.pt 100 640
python train_rec.py
python serve.py      # mo http://127.0.0.1:8000/