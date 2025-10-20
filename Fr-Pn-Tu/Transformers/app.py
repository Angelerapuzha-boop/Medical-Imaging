import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor
import gradio as gr
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Define the paths to your models
model_pneumonia_path = r"C:\Users\Athul\Downloads\Compressed\archive\chest_xray\medical-image-classifier\medical_image_classifier_web\medical-image-classifier-standalone\Pneu-Frac-Tumo\Fr-Pn-Tu\Transformers"
model_fracture_path = r"C:\Users\Athul\Downloads\Compressed\archive\chest_xray\medical-image-classifier\medical_image_classifier_web\medical-image-classifier-standalone\Pneu-Frac-Tumo\Fr-Pn-Tu\Transformers\fracture_model.h5"
model_tumor_path = r"C:\Users\Athul\Downloads\Compressed\archive\chest_xray\medical-image-classifier\medical_image_classifier_web\medical-image-classifier-standalone\Pneu-Frac-Tumo\Fr-Pn-Tu\Transformers\tumor_model.h5"

# Load the ViT model (for pneumonia detection)
model_pneumonia = AutoModelForImageClassification.from_pretrained(model_pneumonia_path)

# Load CNN models for fracture and tumor detection
model_fracture = load_model(model_fracture_path)
model_tumor = load_model(model_tumor_path)

# Define image processor for the ViT model
processor_pneumonia = AutoImageProcessor.from_pretrained(model_pneumonia_path)

# Define the prediction function
def predict(image, model_type):
    # Convert the uploaded image to a numpy array
    image = Image.fromarray(np.array(image))
    
    if model_type == 'pneumonia':
        # Prepare the image for the ViT model
        inputs = processor_pneumonia(images=image, return_tensors="pt")
        outputs = model_pneumonia(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
        return "Pneumonia" if prediction == 0 else "Normal"
    
    elif model_type == 'fracture':
        # Preprocess the image for the CNN model (fracture detection)
        image_resized = image.resize((224, 224))  # Resize to fit the model input size
        image_array = np.array(image_resized) / 255.0  # Normalize the image
        image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension
        prediction = model_fracture.predict(image_array)
        return "Fracture" if prediction < 0.5 else "No Fracture"
    
    elif model_type == 'tumor':
        # Preprocess the image for the CNN model (tumor detection)
        image_resized = image.resize((224, 224))  # Resize to fit the model input size
        image_array = np.array(image_resized) / 255.0  # Normalize the image
        image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension
        prediction = model_tumor.predict(image_array)
        return "Tumor" if prediction > 0.5 else "No Tumor"

# Define the Gradio interface
inputs = [
    gr.Image(type="pil", label="Upload X-ray Image"),
    gr.Dropdown(choices=["pneumonia", "fracture", "tumor"], label="Select Condition")
]
outputs = gr.Textbox(label="Prediction")

# Create the Gradio app
gr.Interface(fn=predict, inputs=inputs, outputs=outputs).launch()
