import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model('model/flower_model.h5')

# Class names
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Image path
img_path = 'test.jpg'   # 👈 put your image name here

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]

print("Predicted Flower:", predicted_class)