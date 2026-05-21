import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("dataset.csv")

# Convert labels into numbers
data['label'] = data['label'].map({'phishing': 1, 'safe': 0})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['text'],
    data['label'],
    test_size=0.3,
    random_state=42
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model (better than Naive Bayes for internship impression)
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("\n=== MODEL PERFORMANCE ===")
print("Accuracy:", acc)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Function to test new email
def predict_email(text):
    vec = vectorizer.transform([text])
    result = model.predict(vec)

    if result[0] == 1:
        return "⚠️ Phishing Email Detected"
    else:
        return "✅ Safe Email"


# Example Testing
print("\n=== TEST EXAMPLE ===")
print(predict_email("Urgent verify your account http://fake.com"))
print(predict_email("Your meeting is scheduled tomorrow"))