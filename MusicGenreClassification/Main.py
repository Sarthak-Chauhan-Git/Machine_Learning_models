import argparse
import os
from pathlib import Path
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Function to extract features from an audio file
def extract_features(file_path):
    # Load audio file
    y, sr = librosa.load(file_path, duration=30)
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    # Take the mean of the MFCCs
    mfccs_mean = np.mean(mfccs.T, axis=0)
    return mfccs_mean

# Load dataset and extract features
def load_dataset(data_path):
    features = []
    labels = []
    for genre in os.listdir(data_path):
        genre_path = os.path.join(data_path, genre)
        if os.path.isdir(genre_path):  # Check if it's a directory
            print(f'Processing genre: {genre}')  # Print the genre being processed
            for file in os.listdir(genre_path):
                if file.endswith('.wav'):
                    file_path = os.path.join(genre_path, file)
                    mfccs_mean = extract_features(file_path)
                    features.append(mfccs_mean)
                    labels.append(genre)  # Use the folder name as the label
    return np.array(features), np.array(labels)

# Load dataset
ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Exploratory audio genre classifier")
parser.add_argument("--data-dir", type=Path, default=ROOT / "GZNAT-music-dataset" / "Data" / "genres_original")
parser.add_argument("--test-file", type=Path, default=None, help="Optional audio file you are authorized to use")
args = parser.parse_args()
data_path = args.data_dir
if not data_path.is_dir():
    parser.error(f"Data directory not found: {data_path}")
X, y = load_dataset(data_path)

if len(X) == 0:
    print("No audio files found in the specified directory.")
else:
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train multiple models
    models = {
        'Random Forest': RandomForestClassifier(),
        'SVM': SVC(),
        'KNN': KNeighborsClassifier(),
        'Gradient Boosting': GradientBoostingClassifier(),
        'Logistic Regression': LogisticRegression(max_iter=2000),  # Increased max_iter
        'AdaBoost': AdaBoostClassifier(algorithm='SAMME')  # Specify the algorithm
    }

    best_model = None
    best_accuracy = 0

    print("\n==============================")
    print(" Model Performance Evaluation ")
    print("==============================\n")

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f'{model_name:<25} Accuracy: {accuracy:.2%}')  # Format as percentage
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model_name

    print("\n==============================")
    print(f' Best Model: {best_model} with accuracy: {best_accuracy:.2%}')  # Format as percentage
    print("==============================\n")

    # Inference is optional; only use an audio file you have permission to use.
    if args.test_file is None:
        raise SystemExit(0)
    test_file_path = args.test_file
    if not test_file_path.is_file():
        parser.error(f"Test audio not found: {test_file_path}")
    test_features = extract_features(test_file_path).reshape(1, -1)
    test_features = scaler.transform(test_features)  # Scale the test features

    # Use the best model to predict
    if best_model == 'Random Forest':
        model = RandomForestClassifier()
    elif best_model == 'SVM':
        model = SVC()
    elif best_model == 'KNN':
        model = KNeighborsClassifier()
    elif best_model == 'Gradient Boosting':
        model = GradientBoostingClassifier()
    elif best_model == 'Logistic Regression':
        model = LogisticRegression(max_iter=2000)  # Ensure consistency with training
    else:
        model = AdaBoostClassifier(algorithm='SAMME')  # Ensure consistency with training

    model.fit(X_train, y_train)  # Train the best model again
    predicted_genre = model.predict(test_features)
    predicted_genre_label = label_encoder.inverse_transform(predicted_genre)

    print("=====================================")
    print(f' Predicted Genre for "{test_file_path}": {predicted_genre_label[0]}')
    print("=====================================")