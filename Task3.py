# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, confusion_matrix
from xgboost import XGBClassifier
from scipy.sparse import hstack
import joblib

# Load dataset
df = pd.read_csv("Dataset.csv")
df = df[['Average Cost for two', 'Aggregate rating', 'Votes', 'Cuisines']]
df.dropna(inplace=True)

# Cuisine simplification functions
def classify_international_subcategory(cuisine):
    cuisine = cuisine.lower()
    east_asian = ['chinese', 'japanese', 'korean', 'cantonese', 'taiwanese']
    southeast_asian = ['thai', 'indonesian', 'vietnamese', 'malaysian', 'burmese', 'filipino', 'sunda', 'singaporean']
    south_asian = ['pakistani', 'nepalese', 'sri lankan', 'naga']
    middle_eastern = ['iranian', 'persian', 'lebanese', 'turkish', 'israeli']
    european = ['italian', 'french', 'spanish', 'german', 'greek', 'armenian', 'portuguese', 'british', 'irish', 'belgian', 'european', 'scottish']
    american = ['american', 'new american', 'canadian']
    african = ['african', 'south african', 'durban']
    latin_american = ['mexican', 'brazilian', 'argentine', 'peruvian', 'cuban', 'caribbean', 'latin american', 'mineira']
    oceanian = ['australian', 'modern australian', 'kiwi']
    fusion_other = ['asian fusion', 'asian', 'modern indian', 'fusion', 'international', 'world cuisine', 'contemporary', 'deli']

    if any(x in cuisine for x in east_asian):
        return 'East Asian'
    elif any(x in cuisine for x in southeast_asian):
        return 'Southeast Asian'
    elif any(x in cuisine for x in south_asian):
        return 'South Asian (non-Indian)'
    elif any(x in cuisine for x in middle_eastern):
        return 'Middle Eastern'
    elif any(x in cuisine for x in european):
        return 'European'
    elif any(x in cuisine for x in american):
        return 'American'
    elif any(x in cuisine for x in african):
        return 'African'
    elif any(x in cuisine for x in latin_american):
        return 'Latin American'
    elif any(x in cuisine for x in oceanian):
        return 'Oceanian'
    elif any(x in cuisine for x in fusion_other):
        return 'Fusion/Other'
    else:
        return 'Unclassified'

def simplify_cuisine(cuisine):
    cuisine = cuisine.lower()
    indian = ['indian', 'mughlai', 'hyderabadi', 'lucknowi', 'awadhi', 'bihari', 'maharashtrian', 'kashmiri', 'kerala', 'chettinad', 'malwani', 'mangalorean', 'rajasthani', 'north indian', 'south indian', 'andhra', 'gujarati', 'oriya']
    fast_food = ['fast food', 'burger', 'pizza', 'sandwich', 'street food', 'gourmet fast food']
    sweet = ['dessert', 'bakery', 'ice cream', 'sweet', 'patisserie', 'cake', 'mithai', 'chocolate', 'pastry']
    international = ['chinese', 'italian', 'japanese', 'asian', 'asian fusion', 'thai', 'indonesian', 'vietnamese', 'korean', 'continental', 'mediterranean', 'french', 'spanish', 'german', 'greek', 'portuguese', 'iranian', 'persian', 'lebanese', 'turkish', 'african', 'american', 'mexican', 'brazilian', 'argentine', 'canadian', 'british', 'irish', 'cuban', 'malaysian', 'peruvian', 'armenian', 'singaporean', 'sunda', 'taiwanese', 'new american', 'modern australian', 'moroccan', 'latin american', 'caribbean', 'cantonese', 'deli', 'european', 'middle eastern', 'south american', 'south african', 'mineira', 'burmese', 'naga', 'nepalese', 'pakistani', 'sri lankan', 'philippine', 'filipino', 'asian', 'israeli']
    beverages = ['beverages', 'juices', 'tea', 'coffee', 'bubble tea', 'drinks only']
    healthy = ['salad', 'healthy food', 'vegetarian']
    seafood = ['seafood', 'fish and chips']
    bbq_grill = ['bbq', 'grill', 'charcoal grill', 'steak', 'kebab', 'teriyaki', 'raw meats', 'ramen', 'dim sum', 'sushi']
    breakfast = ['breakfast']

    if any(x in cuisine for x in indian):
        return 'Indian'
    elif any(x in cuisine for x in fast_food):
        return 'Fast Food'
    elif any(x in cuisine for x in sweet):
        return 'Sweet & Dessert'
    elif any(x in cuisine for x in international):
        return 'International - ' + classify_international_subcategory(cuisine)
    elif any(x in cuisine for x in beverages):
        return 'Beverage'
    elif any(x in cuisine for x in healthy):
        return 'Healthy'
    elif any(x in cuisine for x in seafood):
        return 'Seafood'
    elif any(x in cuisine for x in bbq_grill):
        return 'Grill/BBQ'
    elif any(x in cuisine for x in breakfast):
        return 'Breakfast'
    else:
        return 'Other'

# Apply cuisine simplification
df['Cuisine Category'] = df['Cuisines'].apply(simplify_cuisine)

# Prepare data
X_numeric = df[['Aggregate rating', 'Votes']]
X_text = df['Cuisines']
y = df['Cuisine Category']

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
joblib.dump(le, 'cuisine_classifier_label_encoder.pkl')

# Split data
X_numeric_train, X_numeric_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_numeric, X_text, y_encoded, test_size=0.2, random_state=42)

# Scale numeric features
scaler = StandardScaler()
X_numeric_train_scaled = scaler.fit_transform(X_numeric_train)
X_numeric_test_scaled = scaler.transform(X_numeric_test)

# TF-IDF on Cuisines
tfidf = TfidfVectorizer(max_features=100)
X_tfidf_train = tfidf.fit_transform(X_text_train)
X_tfidf_test = tfidf.transform(X_text_test)

# Combine features
X_train = hstack([X_numeric_train_scaled, X_tfidf_train])
X_test = hstack([X_numeric_test_scaled, X_tfidf_test])

# Train XGBoost model with balanced class weight and tuned parameters
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    random_state=42 # Use custom reweighting if class imbalance is severe
)
model.fit(X_train, y_train)

# Save model components
joblib.dump(model, 'cuisine_classifier_model.pkl')
joblib.dump(scaler, 'cuisine_scaler.pkl')
joblib.dump(tfidf, 'cuisine_tfidf.pkl')

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='weighted', zero_division=0))
print("Recall:", recall_score(y_test, y_pred, average='weighted', zero_division=0))

# Classification report
present_labels = np.unique(y_test)
class_names = le.inverse_transform(present_labels)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, labels=present_labels, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=present_labels)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
