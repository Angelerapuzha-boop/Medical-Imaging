from transformers import AutoModelForImageClassification

# Replace with the path to your saved .bin file and config.json
model = AutoModelForImageClassification.from_pretrained("C:/Users/Athul/Downloads/Compressed/archive/chest_xray/medical-image-classifier/medical_image_classifier_web/medical-image-classifier-standalone/Pneu-Frac-Tumo/Fr-Pn-Tu/Transformers/")

# Print the architecture
print(model)
