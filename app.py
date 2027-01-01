
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import uuid

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "flower.keras")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# Class names (must match your training order)
class_names = [
    'Daisy',
    'Dandelion',
    'Roses',
    'Sunflower',
    'Tulips'
]

# Get input image size from model
IMG_HEIGHT = model.input_shape[1]
IMG_WIDTH = model.input_shape[2]


@app.route('/', methods=['GET', 'POST'])
def index():

    prediction = None
    confidence = None
    image_path = None
    error = None

    if request.method == 'POST':

        if 'file' not in request.files:
            error = 'Please select an image.'
            return render_template(
                'index.html',
                error=error
            )

        file = request.files['file']

        if file.filename == '':
            error = 'No image selected.'
            return render_template(
                'index.html',
                error=error
            )

        try:
            # Open uploaded image
            image = Image.open(file).convert('RGB')

            # Resize image to model input dimensions
            image = image.resize((IMG_WIDTH, IMG_HEIGHT))

            # Convert image into numpy array
            img_array = np.array(image, dtype=np.float32)

            # Normalize pixel values
            img_array = img_array / 255.0

            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            yhat = model.predict(img_array, verbose=0)

            # Get predicted class
            predicted_index = np.argmax(yhat[0])

            prediction = class_names[predicted_index]

            confidence = round(
                float(yhat[0][predicted_index]) * 100, 2
            )

            # Save uploaded image
            filename = str(uuid.uuid4()) + '.jpg'

            image_path = os.path.join(
                app.config['UPLOAD_FOLDER'],
                filename
            )

            image.save(image_path, format='JPEG')

        except Exception as e:
            error = f'Unable to process image: {str(e)}'

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        image_path=image_path,
        error=error
    )


if __name__ == '__main__':
    app.run(debug=True)
