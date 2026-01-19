from flask import Flask, render_template, Response
import cv2
import numpy as np
import os
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)

model_path = os.path.join('model', 'chicken_disease_model_efficientnetb0_final.h5')
print(f"Attempting to load model from: {os.path.abspath(model_path)}")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at: {model_path}")

# Load the model
model = load_model(model_path)

label_encoder_path = os.path.join('model', 'label_encoder.pkl')
print(f"Attempting to load label encoder from: {os.path.abspath(label_encoder_path)}")
if not os.path.exists(label_encoder_path):
    raise FileNotFoundError(f"Label encoder file not found at: {label_encoder_path}")

# Load the label encoder
with open(label_encoder_path, 'rb') as f:
    label_encoder = pickle.load(f)

def generate_frames():
    cap = cv2.VideoCapture(0)  # Adjust camera index if needed

    confidence_threshold = 60.0  # Only show predictions if confidence >= 60%

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Preprocess frame for model input
        img = cv2.resize(frame, (224, 224))  # Resize to your model's input size
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Predict
        prediction = model.predict(img_array)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = float(np.max(prediction)) * 100
        predicted_label = label_encoder.classes_[predicted_class]
        label_text = f"{predicted_label}: {confidence:.2f}%"

        if confidence >= confidence_threshold:
            if predicted_label.lower() != 'healthy':
                # Draw red bounding box around full frame for disease
                height, width, _ = frame.shape
                cv2.rectangle(frame, (5,5), (width-5, height-5), (0,0,255), 3)
                (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                cv2.rectangle(frame, (5, 5), (5 + text_width + 10, 5 + text_height + 10), (0,0,255), -1)
                cv2.putText(frame, label_text, (10, text_height + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # Healthy label in green, no box
                cv2.putText(frame, label_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            # Confidence too low - don't show any label or box
            pass

        # Encode the frame in JPEG format
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # Yield frame in byte format to be sent in the response
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)

