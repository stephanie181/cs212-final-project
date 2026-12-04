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