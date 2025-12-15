# MNIST Digit Classifier - Streamlit App

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install streamlit matplotlib torch torchvision pillow
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📖 How to Use

1. **Upload an Image**: Click "Choose an image..." and select an image file containing a handwritten digit
2. **View Results**: The app will show:
   - Your original image
   - The preprocessed 28x28 grayscale image
   - The predicted digit with confidence score
   - A probability distribution chart showing confidence for all digits (0-9)

## 💡 Tips for Best Results

- Use clear images with dark digits on light backgrounds
- The model expects handwritten digits similar to MNIST dataset
- You can draw a digit on paper and photograph it
- Or use a drawing app to create digital digits

## 🔧 Features

- ✅ Real-time digit recognition
- ✅ Visual preprocessing pipeline
- ✅ Confidence scores for all possible digits
- ✅ Interactive probability chart
- ✅ Supports PNG, JPG, JPEG, BMP formats

## 📊 Model Information

The app uses a Simple CNN model trained on the MNIST dataset:

- Input: 28x28 grayscale images
- Output: Probability distribution over digits 0-9
- Architecture: 2 convolutional layers + 2 fully connected layers

## 🗂️ Project Structure

```
.
├── app.py                      # Streamlit application
├── inference/
│   ├── model.py               # Model architecture and loading
│   ├── preprocess.py          # Image preprocessing functions
│   └── model/
│       └── mnist-cnn/
│           └── INPUT_model_path/
│               └── mnist_cnn.pt   # Trained model weights
└── requirements.txt           # Python dependencies
```
