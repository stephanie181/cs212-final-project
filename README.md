# Recycle Right
- Created by Stephanie Rodriguez, CS212 December 2026
- Used Claude for debugging and tutoring

A web app that identifies the material of a household item from a photo and tells you how to recycle it, following Lane County, Oregon rules.

## Requirements

- **Python 3.14** is required. Python 3.15 will not work because TensorFlow does not support it yet.
- Check your version:
  - Mac: `python3 --version`
  - Windows: `python --version`
- If you don't have 3.14, download it from [python.org/downloads](https://www.python.org/downloads/).

## How to run

1. Open a terminal in the project folder.
2. Create a virtual environment:
   - Mac: `python3.14 -m venv venv`
   - Windows: `py -3.14 -m venv venv`
3. Turn it on:
   - Mac: `source venv/bin/activate`
   - Windows: `venv\Scripts\activate`
4. Install the packages: `pip install -r requirements.txt`
5. Start the app:
   - Mac: `python3 app.py`
   - Windows: `python app.py`
6. Open http://127.0.0.1:5001 in your browser.

## Run the tests

With the environment on, run `pytest`. All 4 tests should pass.

## How the model was made

The model is saved as `recycle_model_v5.keras`, so you don't need to train anything to run the app. To retrain it, download the Recyclable and Household Waste Classification dataset from Kaggle into a folder called `household-products`, run `prepare_data.py` to sort the photos into six groups, then run `train_v5.py`. To check the model's accuracy for each class, run `evaluate.py`.

## How well it works

The model got about 90% right on a held-out set of 2,060 photos it hadn't seen during training. It can still make mistakes, like telling clear glass jars apart from plastic. If the model is less than 60% sure, the app asks for a clearer photo instead of guessing. Recycling advice follows Lane County, Oregon rules and may differ elsewhere.

## Earlier version (v4) results

v4 used the same MobileNetV2 setup without fine-tuning. Its model file has since been replaced by v5.

```
              precision    recall  f1-score   support

   cardboard       0.90      0.95      0.92       191
       glass       0.89      0.77      0.83       316
       metal       0.91      0.87      0.89       413
       paper       0.84      0.86      0.85       284
     plastic       0.83      0.83      0.83       504
       trash       0.70      0.78      0.74       352

    accuracy                           0.84      2060
```

## v5 Results (fine-tuned model)

### What changed from v4

- Added `RandomContrast(0.2)` to the data augmentation layers.
- Added a fine-tuning round: after the first 20 epochs, MobileNetV2's top layers were unfrozen (the first 100 layers and all BatchNormalization layers stayed frozen) and trained for 10 more epochs with a low learning rate (1e-5).
- Raised the app's low-confidence cutoff from 0.5 to 0.6, so unsure predictions ask for a clearer photo instead of guessing.

### Validation results (2,060 images the model did not train on)

| Class | v4 recall | v5 recall |
| --- | --- | --- |
| cardboard | 0.95 | 0.95 |
| glass | 0.77 | 0.84 |
| metal | 0.87 | 0.95 |
| paper | 0.86 | 0.87 |
| plastic | 0.83 | 0.91 |
| trash | 0.78 | 0.87 |
| **Overall accuracy** | **0.84** | **0.90** |

Trash precision improved from 0.70 to 0.82, so fewer recyclable items are wrongly sent to trash.

### Real-world test images (from Google Images)

| Item | Should be | v4 | v5 |
| --- | --- | --- | --- |
| Sierra Mist cans | metal | trash (86%) | metal (91%) |
| Pink soda can | metal | trash (52%) | metal (97%) |
| Signature Select jar | glass | glass (59%) | glass (84%) |
| Rao's jar | glass | plastic (80%) | plastic (71%) |
| Tissue box | cardboard | trash (77%) | not sure (50%) |
| Suave bottle (glossy, opaque green) | plastic | metal | metal (98%) |
| Suave bottle (different scent) | plastic | not tested | plastic (92%) |
| Suave bottle (clear, light green shampoo) | plastic | not tested | plastic (98%) |

### Known limitations

- **Glass vs. plastic:** Glass is still the weakest class. Clear glass jars with large labels are sometimes classified as plastic (24 glass validation images were predicted as plastic).
- **Shiny plastic vs. metal:** Glossy, opaque plastic bottles can be classified as metal, sometimes with very high confidence. A glossy green Suave bottle was labeled metal (98%), while a different, clear Suave bottle with light green shampoo inside was correctly labeled plastic (98%). This suggests the model has learned "shiny surface" as a sign of metal. It also shows that high confidence does not always mean a correct answer, so the 60% check can't catch every mistake.
- **Trash as a catch-all:** The trash class includes many different items (cups, clothing, shoes, styrofoam), so unfamiliar objects sometimes lean toward trash.
- **Dataset vs. real-world photos:** The model scores higher on dataset images than on everyday photos with busy backgrounds, multiple items, or unusual labels.
- **Low-confidence check:** Predictions under 60% confidence show a "not sure" message instead of a recycling tip.
