import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
import tensorflow as tf

# --- 1. Lecture des données ---
# Importation et chargement des données Fashion MNIST
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

# Nomination des classes
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# --- 2. Exploration des données (Affichage des formats) ---
print("## Exploration des données")
print(f"Format des images d'entraînement (train_images.shape): {train_images.shape}")
print(f"Nombre d'étiquettes d'entraînement (len(train_labels)): {len(train_labels)}")
print(f"Exemple d'étiquettes d'entraînement (train_labels[0:5]): {train_labels[0:5]}")
print(f"Format des images de test (test_images.shape): {test_images.shape}")
print(f"Nombre d'étiquettes de test (len(test_labels)): {len(test_labels)}\n")

# --- 3. Prétraitement des données ---
# Mise à l'échelle des valeurs de pixels de 0-255 à 0-1
train_images = train_images / 255.0  
test_images = test_images / 255.0

# Fonction pour afficher une image
def plot_image(i, predictions_array, true_label, img):
    true_label, img = true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    plt.imshow(img, cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = 'blue'  # Prédiction correcte
    else:
        color = 'red'   # Prédiction incorrecte

    plt.xlabel(f"{class_names[predicted_label]} ({100*np.max(predictions_array):.0f}%)", 
               color=color)

# Fonction pour afficher un graphique à barres des probabilités
def plot_value_array(i, predictions_array, true_label):
    true_label = true_label[i]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    thisplot[predicted_label].set_color('red')
    thisplot[true_label].set_color('blue')

# Affichage des 25 premières images de l'ensemble d'entraînement
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
plt.suptitle("25 premières images de l'ensemble d'entraînement avec nom de classe", y=1.02)
plt.savefig("train_images_sample.png")

# --- 4. Construction et Compilation du modèle ---
# Construction du modèle
model = tf.keras.Sequential([
    # Couche Flatten pour transformer 28x28 en 784
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    # Première couche Dense de 128 neurones (ReLU par défaut)
    tf.keras.layers.Dense(128, activation='relu'),
    # Dernière couche Dense de 10 neurones (logits)
    tf.keras.layers.Dense(10)
])

# Compilation du modèle
model.compile(optimizer='adam',
              # Loss SparseCategoricalCrossentropy car les étiquettes sont des entiers (0-9)
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# --- 5. Entraînement du modèle ---
print("## Entraînement du modèle")
# Entraînement avec 10 époques (valeur courante pour Fashion-MNIST)
history = model.fit(train_images, train_labels, epochs=10)

# --- 6. Évaluation du modèle ---
print("\n## Évaluation du modèle")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print('\nTest accuracy:', test_acc)

# --- 7. Faire des prédictions ---
# Ajout d'une couche Softmax pour obtenir des probabilités
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])

# Prédictions sur l'ensemble de test
predictions = probability_model.predict(test_images)

# Affichage de la première prédiction (probabilités)
print("\n## Prédictions (Exemple 0)")
print("Probabilités de la première image (predictions[0]):")
print(predictions[0])

# Affichage de la classe prédite avec la plus haute confiance
print(f"Classe prédite (index) : {np.argmax(predictions[0])}")
print(f"Nom de la classe prédite : {class_names[np.argmax(predictions[0])]}")

# Affichage de l'étiquette réelle (test_labels[0])
print(f"Étiquette réelle (index) : {test_labels[0]}")
print(f"Nom de l'étiquette réelle : {class_names[test_labels[0]]}")

# Représentation graphique des 10 prédictions de classe pour la première image
print("\n## Représentation graphique des 10 prédictions pour la première image")
i = 0
plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plot_image(i, predictions[i], test_labels, test_images)
plt.subplot(1,2,2)
plot_value_array(i, predictions[i], test_labels)
plt.suptitle(f"Prédiction pour l'image {i}", y=1.05)
plt.savefig("prediction_first_image.png")

# --- 8. Vérifier les prédictions (Affichage de plusieurs résultats) ---
# Affichage des 15 premières images, leurs prédictions, et le graphique de probabilités
num_rows = 5
num_cols = 3
num_images = num_rows*num_cols
plt.figure(figsize=(2*2*num_cols, 2*num_rows))
for i in range(num_images):
  plt.subplot(num_rows, 2*num_cols, 2*i+1)
  plot_image(i, predictions[i], test_labels, test_images)
  plt.subplot(num_rows, 2*num_cols, 2*i+2)
  plot_value_array(i, predictions[i], test_labels)
plt.tight_layout()
plt.savefig("predictions_multiple_images.png")

# --- 9. Utiliser le modèle entraîné (Prédiction sur une seule image) ---
print("## Utiliser le modèle entraîné sur une seule image")
# Sélection de l'image (par exemple la 1ère dans le jeu de test, index 1)
img = test_images[1] 
print(f"Forme de l'image seule : {img.shape}")

# Ajout de l'image à un lot (batch) où elle est le seul membre
img = (np.expand_dims(img,0))
print(f"Forme de l'image dans un lot (batch) : {img.shape}")

# Prédiction
predictions_single = probability_model.predict(img) 
print(f"Prédiction sur l'image seule (probabilités): {predictions_single}")

# Représentation graphique de la prédiction
i = 1
plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plot_image(i, predictions_single[0], test_labels, test_images) # Utilisation de test_labels[1] comme étiquette réelle
plt.subplot(1,2,2)
plot_value_array(i, predictions_single[0], test_labels) # Utilisation de test_labels[1] comme étiquette réelle
_ = plt.xticks(range(10), class_names, rotation=45) 
plt.suptitle(f"Prédiction sur l'image seule (index 1)", y=1.05)
plt.savefig("prediction_single_image.png")

# Affichage du résultat final (indice de la classe prédite)
print(f"Indice de la classe prédite pour l'image seule : {np.argmax(predictions_single[0])}")