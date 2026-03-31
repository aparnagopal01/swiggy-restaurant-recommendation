import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/cleaned_data.csv")
final_df = pd.read_csv("data/encoded_data.csv")

with open("models/encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

st.title("Swiggy Restaurant Recommendation System")

city = st.selectbox("Select City", df['city'].unique())
cuisine = st.selectbox("Select Cuisine", df['cuisine'].unique())

rating = st.slider("Select Rating", 0.0, 5.0, 4.0)
rating_count = st.slider("Rating Count", 0, 500,100)
cost = st.slider("Cost", 50, 1000, 300)

def recommend_restaurants(input_vector, top_n = 5):
    similarities = cosine_similarity(input_vector, final_df)[0]
    similar_indices = similarities.argsort()[::-1][1:top_n+1]
    return similar_indices

if st.button("Get Recommendations"):

    user_input = {
        'city': city,
        'cuisine': cuisine,
        'rating': rating,
        'rating_count': rating_count,
        'cost': cost
    }

    input_df = pd.DataFrame([user_input])

    categorical_cols = ['city', 'cuisine']
    numerical_cols = ['rating', 'rating_count', 'cost']

    encoded_input = encoder.transform(input_df[categorical_cols])
    encoded_input_df = pd.DataFrame(
        encoded_input,
        columns=encoder.get_feature_names_out(categorical_cols)
    )

    final_input = pd.concat([input_df[numerical_cols], encoded_input_df], axis=1)

    final_input = final_input.reindex(columns=final_df.columns, fill_value=0)

    input_vector = final_input.values.reshape(1, -1)

    recommended_indices = recommend_restaurants(input_vector)

    results = df.iloc[recommended_indices][['name', 'city', 'cuisine', 'rating', 'cost']]

    st.write("### Recommended Restaurants:")
    st.dataframe(results)