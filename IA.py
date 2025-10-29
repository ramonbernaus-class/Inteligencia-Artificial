from keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# Carreguem el model de la IA
model = load_model("keras_Model.h5", compile=False)

# Carreguem les etiquetes d'aquesta
class_names = [line.strip().split(" ", 1)[1] for line in open("labels.txt")]

# Carreguem la imatge de proba
image_path = "prueba_color.jpg"
image = Image.open(image_path).convert("RGB")

# Si la imatge no te els valors exactes la retallem 
image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
image_array = np.asarray(image)
normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
data = np.expand_dims(normalized_image_array, axis=0)

# Fem la prediccio 
prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index]
confidence_score = prediction[0][index]

# Mostra el resultat 
print(f"Color detectado: {class_name} (confianza: {confidence_score:.2f})")
