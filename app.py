from flask import Flask, request, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import io
from PIL import Image, ImageOps

app = Flask(__name__)
model = tf.keras.models.load_model("recycle_model_v4.keras")
class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
recycling_tips = {
    "cardboard": [
    "Flatten it and keep it dry.",
    "Remove any tape or food-soiled parts.",
    "Bin: curbside recycling bin, or take to a transfer station."],

    "glass": [
    "Rinse it and let it drip dry.",
    "Bottles and jars only, any color.",
    "No window glass, vases, Pyrex, light bulbs, or drinking glasses.",
    "Beverage bottles have a 10 cent deposit, so return them to a redemption center for your money back.",
    "Bin: curbside recycling box, or take to a transfer station."],

    "metal": [
    "Rinse food cans so no food is left.",
    "Lids and labels are okay.",
    "Empty metal water bottles and wiped-clean empty paint cans are okay too.",
    "Soda and beer cans have a 10 cent deposit, so return them to a redemption center for your money back.",
    "Bin: curbside recycling box, or take to a transfer station." ],

    "paper": [
    "Must be clean, dry, and free of food.",
    "Newspaper, magazines, office paper, junk mail, and cereal boxes are all fine.",
    "No shredded paper, paper plates, cups, napkins, tissues, waxed cardboard, or food-stained paper.",
    "Bin: curbside recycling box, or take to a transfer station."],

    "plastic": [
    "Rinse and dry it.",
    "Bottles, jars, jugs, tubs, and pots only, at least 2 by 2 inches, with the cap twisted on. Don't flatten them.",
    "Straws are not recyclable.",
    "Water and soda bottles have a 10 cent deposit, so return them to a redemption center for your money back.",
    "Bin: curbside recycling box, or take to a transfer station.",
    "Plastic bags and film do not go in the bin. Take them to a store drop-off like Albertsons, Safeway, Fred Meyer, or Winco."],

    "plastic": [
    "Rinse and dry it.",
    "Bottles, jars, jugs, tubs, and pots only, at least 2 by 2 inches, with the cap twisted on. Don't flatten them.",
    "Only plastics marked #1, #2, or #5 are accepted. Straws are not recyclable.",
    "Water and soda bottles have a 10 cent deposit, so return them to a redemption center for your money back.",
    "Bin: curbside recycling box, or take to a transfer station.",
    "Plastic bags and film do not go in the bin. Take them to a store drop-off like Albertsons, Safeway, Fred Meyer, or Winco."],

        "trash": [
        "This can't be recycled.",
        "Put it in the regular garbage.",
        "If it's food-stained or has mixed materials, it usually belongs here too."]
}

dirty_words = ["greasy", "grease", "sticky", "wet", "stained", "oily", "liquid", "sauce"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["photo"]
    filename = file.filename
    note = request.form.get("note", "").lower()
    note_text = request.form.get("note", "")
    original = ImageOps.exif_transpose(Image.open(file)).convert("RGBA")
    white = Image.new("RGBA", original.size, (255, 255, 255, 255))
    original = Image.alpha_composite(white, original).convert("RGB")
    img = original.resize((180, 180))
    preview = original.copy()
    preview.thumbnail((400, 400))
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG")
    photo_data = base64.b64encode(buffer.getvalue()).decode("utf-8")
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    scores = tf.nn.softmax(predictions[0])
    confidence = float(np.max(scores))
    material = class_names[int(np.argmax(scores))]
    if confidence < 0.5:
        return render_template("index.html", message=f"Not sure about that one (best guess: {material}, {round(confidence * 100)}%). Please try a clearer photo.", filename=filename, photo=photo_data, note=note_text)
    is_dirty = any(word in note for word in dirty_words)
    tip = recycling_tips[material]
    if is_dirty and material != "trash":
        tip = ["Clean it first: rinse it out and let it dry before recycling."] + tip
    return render_template("index.html", material=material, confidence=round(confidence * 100), tip=tip, filename=filename, photo=photo_data, note=note_text)

if __name__ == "__main__":
    app.run(debug=True, port=5001)