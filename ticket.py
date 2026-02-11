import spacy
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

# ============================================
# Load NLP Model
# ============================================
nlp = spacy.load("en_core_web_sm")

# ============================================
# Text Cleaning Function
# ============================================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    doc = nlp(text)
    
    tokens = []
    for token in doc:
        if not token.is_stop and not token.is_punct:
            tokens.append(token.lemma_)
    
    return " ".join(tokens)

# ============================================
# Sample Support Ticket Dataset
# Categories:
# Billing, Technical, Account, General
# ============================================
data = {
    "ticket_text": [
        "I was charged twice for my subscription this month.",
        "My internet connection is not working properly.",
        "Unable to login to my account after password reset.",
        "How can I upgrade my current plan?",
        "The app crashes whenever I try to upload a file.",
        "Please refund my last payment immediately.",
        "Forgot my username and cannot access account.",
        "Need help understanding pricing details.",
        "Server error 500 while accessing dashboard.",
        "Want to change my billing address."
    ],
    "category": [
        "Billing",
        "Technical",
        "Account",
        "General",
        "Technical",
        "Billing",
        "Account",
        "General",
        "Technical",
        "Billing"
    ]
}

df = pd.DataFrame(data)

# ============================================
# Preprocess Text
# ============================================
df["clean_text"] = df["ticket_text"].apply(preprocess_text)

# ============================================
# Train-Test Split
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"], test_size=0.3, random_state=42
)

# ============================================
# Build ML Pipeline
# TF-IDF + Logistic Regression
# ============================================
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

# ============================================
# Train Model
# ============================================
model.fit(X_train, y_train)

# ============================================
# Evaluate Model
# ============================================
y_pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====\n")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================================
# Priority Assignment Logic
# ============================================
def assign_priority(text, predicted_category):
    text = text.lower()
    
    high_keywords = ["immediately", "urgent", "asap", "server error", "crash"]
    medium_keywords = ["not working", "unable", "error", "failed"]
    
    if any(word in text for word in high_keywords):
        return "High"
    elif any(word in text for word in medium_keywords):
        return "Medium"
    elif predicted_category in ["Billing", "Account"]:
        return "Medium"
    else:
        return "Low"

# ============================================
# Test on New Tickets
# ============================================
new_tickets = [
    "Server error 500 and system crashed urgently!",
    "I want to update my payment method.",
    "Cannot login to my account."
]

print("\n===== NEW TICKET PREDICTIONS =====\n")

for ticket in new_tickets:
    clean_ticket = preprocess_text(ticket)
    predicted_category = model.predict([clean_ticket])[0]
    priority = assign_priority(ticket, predicted_category)
    
    print("Ticket:", ticket)
    print("Predicted Category:", predicted_category)
    print("Assigned Priority:", priority)
    print("-" * 50)

# ============================================
# Support Analytics
# ============================================
df["predicted_category"] = model.predict(df["clean_text"])
df["priority"] = df.apply(
    lambda row: assign_priority(row["ticket_text"], row["predicted_category"]),
    axis=1
)

print("\n===== SUPPORT ANALYTICS =====\n")
print("Ticket Category Distribution:\n")
print(df["predicted_category"].value_counts())

print("\nPriority Distribution:\n")
print(df["priority"].value_counts())

# ============================================
# End of System
# ============================================