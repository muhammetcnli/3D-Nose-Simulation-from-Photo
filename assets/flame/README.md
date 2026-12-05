# assets/flame: model dosyaları ve lisansları

Dosyalar indirildiği gibidir, üzerlerinde değişiklik yapılmadı (`nose_refs.json` hariç, o ekibin ürettiği bir dosya).

| Dosya | Kaynak | Lisans |
|---|---|---|
| `flame2023_Open.pkl`, `FLAME2023_Open Readme.pdf` | FLAME 2023 Open, Max Planck Institute for Intelligent Systems, https://flame.is.tue.mpg.de | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([model lisansı](https://flame.is.tue.mpg.de/modellicense.html)) |
| `FLAME_masks.pkl`, `FLAME_masks.gif`, `readme_masks.txt` | FLAME vertex maskeleri, https://flame.is.tue.mpg.de | FLAME sitesinin koşulları |
| `mediapipe_landmark_embedding.npz`, `readme_mediapipe_embedding.txt` | FLAME MediaPipe landmark gömmesi, https://flame.is.tue.mpg.de | FLAME sitesinin koşulları |
| `face_landmarker.task` | Google MediaPipe Face Landmarker, https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | Apache 2.0 |
| `selfie_multiclass_256x256.tflite` | Google MediaPipe Selfie Multiclass Segmenter, https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite | Apache 2.0 |
| `nose_refs.json` | Ekip (`python -m backend.tools --refs`) | proje |
| `uv.npz` | **git'te yok**, `python -m backend.uv` ile üretilir (64 MB) | proje |

FLAME atfı:

> T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. Learning a model of facial shape and expression from 4D scans.
> ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.
