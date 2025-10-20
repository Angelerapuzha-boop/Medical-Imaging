# Medical Imaging App

A comprehensive medical imaging application that uses deep learning models to detect various medical conditions from X-ray images, including pneumonia, bone fractures, and tumors.

## Features

- **Multi-Condition Detection**: Detects pneumonia, bone fractures, and tumors from X-ray images
- **Deep Learning Models**: Utilizes trained TensorFlow/Keras models for accurate predictions
- **User-Friendly Interface**: Built with Gradio for an intuitive web-based interface
- **Real-time Predictions**: Instant results with history tracking

## Project Structure

```
Medical-Imaging-App/
├── Fr-Pn-Tu/
│   ├── CNN/
│   ├── Transformers/
│   ├── app.py          # Main application file
│   ├── pneumonia_model.h5
│   ├── fracture_model.h5
│   └── tumor_model.h5
├── README.md
└── requirements.txt
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Medical-Imaging-App.git
   ```

2. Navigate to the project directory:
   ```bash
   cd Medical-Imaging-App/Fr-Pn-Tu
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   python app.py
   ```

2. Open your web browser and go to `http://localhost:7860` to access the interface

3. Upload an X-ray image and select the detection type (Pneumonia, Fracture, or Tumor)

4. Click "Predict" to get the results

## Requirements

- Python 3.7+
- TensorFlow
- Gradio
- Pillow

For detailed requirements, see [requirements.txt](Fr-Pn-Tu/requirements.txt)

## Models

The application uses pre-trained deep learning models stored as .h5 files:
- `pneumonia_model.h5`: For pneumonia detection
- `fracture_model.h5`: For bone fracture detection
- `tumor_model.h5`: For tumor detection

## Contributing

1. Fork the repository
2. Create a new branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- TensorFlow for deep learning framework
- Gradio for the web interface
- Medical imaging datasets used for training the models