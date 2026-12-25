<img src=".github/banner.jpg" alt="Bisa Cakap spelled in SIBI hand signs, a web app that reads sign language letters from a webcam" width="100%">

# Bisa Cakap

Hold a hand sign up to your webcam and this page tells you which letter it is. It reads SIBI (Sistem Isyarat Bahasa Indonesia), A to Z, and it is made for practice: next to the live prediction there is a picture dictionary of the alphabet and a short explanation of SIBI and BISINDO, the two systems used in Indonesia. The page is in Indonesian.

It started as the final assignment for an Expert Systems course.

## From hand to letter

1. The first 70 frames are averaged into a picture of the background. Keep your hand out of the box while it says "fetching background"
2. Every frame after that is compared with it, and the biggest shape that changed is taken as the hand
3. That shape becomes a black and white cutout of 128 x 128 pixels, like the nine in the banner
4. MobileNetV2 picks one of 26 letters, and it is drawn on the video

## Four models, one winner

All trained in `SignLanguageV1.ipynb`, 32 epochs each, and kept in `model/`:

| File | Network | Accuracy |
| --- | --- | --- |
| `model1.h5` | CNN, Adam | 40.5% |
| `model3.h5` | CNN, RMSprop | 62.1% |
| `mobilenetV2_model.h5` | MobileNetV2, RMSprop | 91.7% |
| **`mobilenetV2_model2.h5`**, used by the app | MobileNetV2, Adam | **92.5%** |

These are scores on the notebook's validation images. Live video is a harder test and has not been measured.

## Trying it

Windows only, because the camera list uses DirectShow and `requirements.txt` pins Windows packages. Made with Python 3.10.9.

```sh
python -m venv app-env
app-env\Scripts\activate
pip install -r requirements.txt
python app.py   # http://localhost:5000
```

The camera is opened on the computer that runs the app, not in the visitor's browser. Set `FLASK_ENV=development` for debug mode, or run `testing.py` for a plain window without Flask.

## The pictures behind it

- `dataset_sibi`: 220 greyscale hand photos per letter. J and Z have one picture each, copied 21 times
- `datasetfix`: the official picture of each letter, copied 21 times
- `Dataset/ScrapingSiba.ipynb`: downloads pictures and videos from the Ministry of Education's SIBI dictionary at `pmpk.kemdikbud.go.id/sibi`, which did not answer in December 2026

The dictionary on the page has every letter except K. The webcam code follows DataFlair's hand sign recognition tutorial.
