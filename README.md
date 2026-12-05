# Recycle Right
A web app that identifies the material of a household item from a photo and tells you how to recycle it, following Lane County, Oregon rules.

## How to run
1. Open a terminal in the project folder.
2. Create a virtual environment:
   - Mac: `python3 -m venv venv`
   - Windows: `python -m venv venv`
3. Turn it on:
   - Mac: `source venv/bin/activate`
   - Windows: `venv\Scripts\activate`
4. Install the packages: `pip install -r requirements.txt`
5. Start the app:
    - Mac: `python3 app.py`
    - Windows: `python app.py`
6. Open http://127.0.0.1:5001 in your browser.

## Run the tests
With the environment on, run `pytest`. All 3 tests should pass.

## How the model was made
The model is saved as recycle_model_v4.keras, so you don't need to train anything to run the app. To retrain it, download the Recyclable and Household Waste Classification dataset from Kaggle into a folder called household-products, run `prepare_data.py` to sort the photos into six groups, then run `train_v3.py`.

## How well it works
The model got about 84% right on a held out set of photos it hadn't seen during training. It can still make mistakes, especially on glossy or colorful items, like a dark green shampoo bottle that it once labeled as metal. If the model is less than 50% sure, the app asks for a clearer photo instead of guessing. Recycling advice follows Lane County, Oregon rules and may differ elsewhere.

## Evaluate data from v4
Found 10300 files belonging to 6 classes.
Using 2060 files for validation.
              precision    recall  f1-score   support

   cardboard       0.90      0.95      0.92       191
       glass       0.89      0.77      0.83       316
       metal       0.91      0.87      0.89       413
       paper       0.84      0.86      0.85       284
     plastic       0.83      0.83      0.83       504
       trash       0.70      0.78      0.74       352

    accuracy                           0.84      2060
   macro avg       0.84      0.84      0.84      2060
weighted avg       0.84      0.84      0.84      2060

[[181   0   1   4   3   2]
 [  2 244  13   3  30  24]
 [  2   5 358   6  19  23]
 [ 12   0   2 245   2  23]
 [  2  20   8  10 418  46]
 [  3   6  13  25  29 276]]

 ## v5 Results (fine-tuned model)

### What changed from v4
   - Added `RandomContrast(0.2)` to the data augmentation layers.
   - Added a fine-tuning round: after the first 20 epochs, MobileNetV2's top layers were unfrozen (first 100 layers and all BatchNormalization layers stayed frozen) and trained for 10 more epochs with a low learning rate (1e-5).
   - Raised the app's low-confidence cutoff from 0.5 to 0.6, so unsure predictions ask for a clearer photo instead of guessing.

   ### Validation results (2,060 images the model did not train on)
   | Class | v4 recall | v5 recall |
|---|---|---|
| cardboard | 0.95 | 0.95 |
| glass | 0.77 | 0.84 |
| metal | 0.87 | 0.95 |
| paper | 0.86 | 0.87 |
| plastic | 0.83 | 0.91 |
| trash | 0.78 | 0.87 |
| **Overall accuracy** | **0.84** | **0.90** |

Trash precision improved from 0.70 to 0.82, so fewer recyclable items are wrongly sent to trash.

### Real-world test images (from Google Images)

| Item | v4 | v5 |
| Sierra Mist cans | trash (86%) | metal (91%)
| Pink soda can | trash (52%) | metal (97%)
| Signature Select jar | glass (59%) | glass (84%)
| Rao's jar | plastic (80%) | plastic (71%)
| Tissue box - cardboard | trash (77%) | not sure (50%)

### Known limitations
- **Glass vs. plastic:** Glass is still the weakest class. Clear glass jars with large labels are sometimes classified as plastic (24 glass validation images were predicted as plastic).
- **Trash as a catch-all:** The trash class includes many different items (cups, clothing, shoes, styrofoam), so unfamiliar objects sometimes lean toward trash.
- **Dataset vs. real-world photos:** The model scores higher on dataset images than on everyday photos with busy backgrounds, multiple items, or unusual labels.
- **Low-confidence check:** Predictions under 60% confidence show a "not sure" message instead of a recycling tip.