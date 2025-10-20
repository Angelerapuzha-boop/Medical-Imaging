import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained models
pneumonia_model = tf.keras.models.load_model("pneumonia_model.h5")
fracture_model = tf.keras.models.load_model("fracture_model.h5")
tumor_model = tf.keras.models.load_model("tumor_model.h5")

# Function to preprocess images
def preprocess_image(image, target_size):
    image = image.resize(target_size)
    image_array = np.array(image) / 255.0  # Normalize
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension
    return image_array

# Prediction functions
def predict_pneumonia(image):
    preprocessed_image = preprocess_image(image, target_size=(128, 128))
    prediction = pneumonia_model.predict(preprocessed_image)[0]
    return "Diseased" if prediction[0] > 0.5 else "Healthy"

def predict_fracture(image):
    preprocessed_image = preprocess_image(image, target_size=(128, 128))
    prediction = fracture_model.predict(preprocessed_image)[0]
    return "Fracture Detected" if prediction[0] > 0.5 else "No Fracture"

def predict_tumor(image):
    preprocessed_image = preprocess_image(image, target_size=(128, 128))
    prediction = tumor_model.predict(preprocessed_image)[0]
    return "Tumor Detected" if prediction[0] > 0.5 else "No Tumor"

# Combined prediction function
def predict(image, detection_type):
    if detection_type == "Pneumonia":
        return predict_pneumonia(image)
    elif detection_type == "Fracture":
        return predict_fracture(image)
    elif detection_type == "Tumor":
        return predict_tumor(image)
    else:
        return "Invalid detection type."

# Gradio Interface
with gr.Blocks() as app:
    history = []

    def update_history(image, detection_type):
        result = predict(image, detection_type)
        history.append((detection_type, result))
        return result, history

    gr.Markdown("# Medical Image Detection System")
    with gr.Row():
        image_input = gr.Image(label="Upload Image", type="pil")
        detection_type = gr.Dropdown(
            ["Pneumonia", "Fracture", "Tumor"], label="Select Detection Type"
        )
    result = gr.Textbox(label="Prediction Result")
    history_table = gr.DataFrame(label="Prediction History", headers=["Type", "Result"])

    predict_button = gr.Button("Predict")
    predict_button.click(
        fn=update_history,
        inputs=[image_input, detection_type],
        outputs=[result, history_table],
    )

app.launch()
