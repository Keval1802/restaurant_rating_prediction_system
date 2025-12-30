import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load and preprocess dataset
df = pd.read_csv("Dataset.csv")  # Replace with your actual file path

# Drop unnecessary columns
df = df.drop(['Restaurant ID', 'Country Code', 'Address', 'Switch to order menu'], axis=1, errors='ignore')

# Handle missing values
df['Cuisines'] = df['Cuisines'].fillna("Unknown")
df['Average Cost for two'] = df['Average Cost for two'].fillna(df['Average Cost for two'].median())
df['Aggregate rating'] = df['Aggregate rating'].fillna(0)
df['Votes'] = df['Votes'].fillna(0)

# Create a combined feature for similarity
df['Profile'] = df['Cuisines'] + ' ' + df['City'] + ' ' + \
                df['Has Online delivery'].astype(str) + ' ' + \
                df['Has Table booking'].astype(str)

# Step 2: TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Profile'])

# Step 3: Cosine Similarity Matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Step 4A: Recommend restaurants by name
def recommend_restaurants(name, top_n=5):
    if name not in df['Restaurant Name'].values:
        return f"Restaurant '{name}' not found in dataset."

    idx = df[df['Restaurant Name'] == name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i[0] for i in sim_scores[1:top_n + 1]]

    return df.iloc[top_indices][['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating']]

# Step 4B: Recommend restaurants by custom preference
def recommend_by_preference(cuisine, city, delivery=True, booking=False, top_n=10):
    user_profile = cuisine + ' ' + city + ' ' + str(delivery) + ' ' + str(booking)
    user_vec = tfidf.transform([user_profile])
    sim_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = sim_scores.argsort()[-top_n:][::-1]

    return df.iloc[top_indices][['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating']]

# Step 5: Testing the recommendation system
if __name__ == "__main__":
    print("Recommendation by Restaurant Name:\n")
    print(recommend_restaurants("Domino's Pizza"))

    print("\nRecommendation by User Preference:\n")
    print(recommend_by_preference(cuisine="Chinese, Pizza, italian", city="Surat", delivery=True, booking=True))
