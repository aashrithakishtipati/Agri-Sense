from tkinter import *
from tkinter import filedialog
import threading
import numpy as np 
import os
import cv2

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.neural_network import MLPClassifier

from skimage import color
from skimage.feature import graycomatrix, graycoprops

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Dense, Flatten, Conv2D
from tensorflow.keras.models import Sequential

# ---------------- GLOBAL ---------------- #
filename = ""
X = None
Y = None
X_train = X_test = y_train = y_test = None
cnn = None

labels = ['Chilli___Bacterial_spot', 'Chilli___healthy','Cotton___Black_rot', 
'Cotton___Esca_(Black_Measles)', 'Cotton___healthy',
'Cotton___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Rice___Brownspot', 'Rice___Healthy', 
'Rice___Leafblast', 'Rice___Leafblight', 'Tomato___Bacterial_spot', 
'Tomato___Early_blight','Tomato___healthy', 'Tomato___Late_blight', 
'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 
'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus']

fertilizers = ['Twice in a month,Mancozeb', 'No fertilizers required','Thielaviopsis', 
'Fungicide', 'No fertilizers required','Micronutrients', 
'NPK Fertilizer', 'No fertilizers required', 'Magnaporthe Oryzae', 
'Xanthomonas Oryzae', 'Balanced Fertilizer', 'Micronutrients',
'No fertilizers required', 'Pathogen related', 'Fungicides', 
'Balanced Fertilizer', 'Natural Predators', 'Potassium', 
'Weed Control', 'Organic Mulch']

# ---------------- SAFE UI UPDATE ---------------- #
def log(msg):
    main.after(0, lambda: text.insert(END, msg + "\n"))

# ---------------- FEATURE FUNCTIONS ---------------- #
def rgb2gray(image):
    return np.array(color.rgb2gray(image) * 255, dtype=np.uint8)

def glcm(image):
    return graycomatrix(image, [1], [0])

def glcm_features(g):
    return np.array([
        graycoprops(g, 'contrast'),
        graycoprops(g, 'energy'),
        graycoprops(g, 'homogeneity')
    ]).flatten()

def extract_features(image):
    gray = rgb2gray(image)
    g = glcm(gray)
    return glcm_features(g)

def getID(name):
    return labels.index(name) if name in labels else 0

# ---------------- GUI FUNCTIONS ---------------- #

def uploadDataset():
    global filename
    filename = filedialog.askdirectory()
    log(filename + " Loaded")

# ---------- FEATURE EXTRACTION (THREAD) ---------- #
def featuresExtraction():
    threading.Thread(target=featuresExtractionProcess).start()

def featuresExtractionProcess():
    global X, Y, X_train, X_test, y_train, y_test

    if filename == "":
        log("Please upload dataset first")
        return

    log("Extracting features... Please wait")

    X, Y = [], []

    for root_dir, dirs, files in os.walk(filename):
        for file in files:
            path = os.path.join(root_dir, file)
            img = cv2.imread(path)

            if img is None:
                continue

            img = cv2.resize(img, (64,64))
            label = getID(os.path.basename(root_dir))

            features = extract_features(img)
            X.append(features)
            Y.append(label)

    X = np.array(X)/255
    Y = np.array(Y)

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

    log("Features Extracted Successfully")

# ---------- METRICS ---------- #
def calculateMetrics(name, pred, y):
    acc = accuracy_score(y, pred) * 100
    log(f"{name} Accuracy: {acc:.2f}%")

# ---------- SVM ---------- #
def runSVM():
    threading.Thread(target=runSVMProcess).start()

def runSVMProcess():
    if X_train is None:
        log("Run feature extraction first")
        return

    log("Training SVM...")
    model = svm.SVC()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    calculateMetrics("SVM", pred, y_test)

# ---------- DNN ---------- #
def runDNN():
    threading.Thread(target=runDNNProcess).start()

def runDNNProcess():
    if X_train is None:
        log("Run feature extraction first")
        return

    log("Training DNN...")
    model = MLPClassifier(max_iter=200)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    calculateMetrics("DNN", pred, y_test)

# ---------- CNN ---------- #
def runCNN():
    threading.Thread(target=runCNNProcess).start()

def runCNNProcess():
    global cnn

    if X is None:
        log("Run feature extraction first")
        return

    log("Training CNN... Please wait")

    Y_cat = to_categorical(Y)
    X_cnn = X.reshape(X.shape[0], X.shape[1], 1, 1)

    cnn = Sequential()
    cnn.add(Conv2D(32, (1,1), activation='relu', input_shape=(X.shape[1],1,1)))
    cnn.add(Flatten())
    cnn.add(Dense(64, activation='relu'))
    cnn.add(Dense(Y_cat.shape[1], activation='softmax'))

    cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    cnn.fit(X_cnn, Y_cat, epochs=5, batch_size=10, verbose=0)

    X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1],1,1)

    pred = cnn.predict(X_test_cnn, verbose=0)
    pred = np.argmax(pred, axis=1)

    calculateMetrics("CNN", pred, y_test)

# ---------- PREDICT ---------- #
def predict():
    threading.Thread(target=predictProcess).start()

def predictProcess():
    global cnn

    if cnn is None:
        log("Train CNN first!")
        return

    file = filedialog.askopenfilename()

    if file == "":
        return

    img = cv2.imread(file)
    img = cv2.resize(img,(64,64))

    feat = extract_features(img)
    feat = np.array(feat).reshape(1,-1)/255
    feat = feat.reshape(feat.shape[0], feat.shape[1],1,1)

    pred = cnn.predict(feat, verbose=0)
    pred = np.argmax(pred)

    cv2.imshow("Result", img)

    log(f"Disease: {labels[pred]}")
    log(f"Fertilizer: {fertilizers[pred]}")

    cv2.waitKey(0)

# ---------------- GUI ---------------- #
main = Tk()
main.title("Plant Disease Detection")

text = Text(main, height=15, width=80)
text.pack()

Button(main, text="Upload Dataset", command=uploadDataset).pack()
Button(main, text="Extract Features", command=featuresExtraction).pack()
Button(main, text="Run SVM", command=runSVM).pack()
Button(main, text="Run DNN", command=runDNN).pack()
Button(main, text="Run CNN", command=runCNN).pack()
Button(main, text="Predict", command=predict).pack()

main.mainloop()