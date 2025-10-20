import gradio as gr
import tensorflow as tf
from PIL import Image
import numpy as np

# Load the CNN model without the optimizer state
model = tf.keras.models.load_model(
    "C:/Users/Athul/Downloads/Compressed/archive/chest_xray/medical-image-classifier/medical_image_classifier_web/medical-image-classifier-standalone/Pneu-Frac-Tumo/Fr-Pn-Tu/CNN/pneumonia_model.keras",
    compile=False
)

# Define preprocessing function
def preprocess_image(image, target_size=(224, 224)):
    image = Image.fromarray(image)  # Convert NumPy array to PIL Image
    image = image.resize(target_size)
    image = np.array(image) / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Define the prediction function
def predict_cnn(image):
    preprocessed_image = preprocess_image(image)
    prediction = model.predict(preprocessed_image)
    label = "Diseased" if prediction[0][0] > 0.5 else "Healthy"
    return label

# Gradio Interface
interface = gr.Interface(
    fn=predict_cnn,
    inputs=gr.inputs.Image(type="numpy", label="Upload X-Ray Image"),
    outputs=gr.outputs.Textbox(label="Prediction"),
    title="Pneumonia Detection (CNN Model)"
)

# Launch Gradio App
if __name__ == "__main__":
    interface.launch()
