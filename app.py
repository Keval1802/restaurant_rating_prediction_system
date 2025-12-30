from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack

# Initialize Flask
app = Flask(__name__)

# Load dataset
df = pd.read_csv('Dataset.csv')

# ===== Part 1: Rating Prediction =====
rating_model = joblib.load('restaurant_rating_model_xgb.pkl')
le_rating = LabelEncoder()
df['Restaurant Name Encoded'] = le_rating.fit_transform(df['Restaurant Name'].astype(str))

# ===== Part 2: Recommendation Setup =====
df['Cuisines'] = df['Cuisines'].fillna("Unknown")
df['Average Cost for two'] = df['Average Cost for two'].fillna(df['Average Cost for two'].median())
df['Aggregate rating'] = df['Aggregate rating'].fillna(0)
df['Votes'] = df['Votes'].fillna(0)

df['Profile'] = df['Cuisines'] + ' ' + df['City'] + ' ' + \
                df['Has Online delivery'].astype(str) + ' ' + \
                df['Has Table booking'].astype(str)

tfidf_reco = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf_reco.fit_transform(df['Profile'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def recommend_restaurants(name, top_n=5):
    if name not in df['Restaurant Name'].values:
        return []
    idx = df[df['Restaurant Name'] == name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i[0] for i in sim_scores[1:top_n + 1]]
    return df.iloc[top_indices][['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating']].to_dict(orient='records')

def recommend_by_preference(cuisine, city, delivery=True, booking=False, top_n=10):
    user_profile = cuisine + ' ' + city + ' ' + str(delivery) + ' ' + str(booking)
    user_vec = tfidf_reco.transform([user_profile])
    sim_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = sim_scores.argsort()[-top_n:][::-1]
    return df.iloc[top_indices][['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating']].to_dict(orient='records')

# ===== Part 3: Cuisine Category Classification Setup =====
# Load pre-trained model and vectorizer
clf_model = joblib.load('cuisine_classifier_model.pkl')
scaler = joblib.load('cuisine_scaler.pkl')
tfidf_clf = joblib.load('cuisine_tfidf.pkl')
label_encoder = joblib.load('cuisine_classifier_label_encoder.pkl')

def classify_cuisine(cuisine_text,  rating, votes):
    X_numeric = scaler.transform([[ rating, votes]])
    X_text = tfidf_clf.transform([cuisine_text])
    X_combined = hstack([X_numeric, X_text])
    pred = clf_model.predict(X_combined)
    label = label_encoder.inverse_transform(pred)[0]
    return label

# ===== Routes =====

@app.route('/')
def index():
    names = le_rating.inverse_transform(sorted(df['Restaurant Name Encoded'].unique()))
    return render_template('Predict.html', restaurants=names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        name = request.form['restaurant']
        features = np.array([[le_rating.transform([name])[0],
                              int(request.form['votes']),
                              float(request.form['cost']),
                              int(request.form['table_booking']),
                              int(request.form['online_delivery']),
                              int(request.form['is_delivering_now']),
                              int(request.form['price_range'])]])
        prediction = rating_model.predict(features)[0]
        names = le_rating.inverse_transform(sorted(df['Restaurant Name Encoded'].unique()))
        return render_template('Predict.html', prediction=round(prediction, 2), restaurants=names)
    except Exception as e:
        return f"Prediction Error: {e}"

@app.route('/recommend', methods=['POST','GET'])
def recommend():
    mode = request.form.get('mode', '')
    if mode == 'name':
        rec = recommend_restaurants(request.form.get('restaurant', ''))
    else:
        rec = recommend_by_preference(
            cuisine=request.form.get('cuisine', ''),
            city=request.form.get('city', ''),
            delivery=request.form.get('delivery') == 'on',
            booking=request.form.get('booking') == 'on'
        )
    names = le_rating.inverse_transform(sorted(df['Restaurant Name Encoded'].unique()))
    return render_template('Recommendation.html', restaurants=names, recommendations=rec)

@app.route('/classify', methods=['GET', 'POST'])
def classify():
    if request.method == 'POST':
        cuisine_text = request.form['cuisine_text']
        rating = float(request.form['rating'])
        votes = int(request.form['votes'])
        result = classify_cuisine(cuisine_text, rating, votes)
        return render_template('classify.html', prediction=result)
    return render_template('classify.html')

# ===== Main =====
if __name__ == '__main__':
    app.run(debug=True)
