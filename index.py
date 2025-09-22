# Part 1: Data Loading and Basic Exploration
import pandas as pd

# Load the data
df = pd.read_csv("metadata.csv")

# Look at first few rows
print("First 5 rows:")
print(df.head())

# Shape of dataframe
print("Shape:", df.shape)

# Data types
print("\nColumn data types:")
print(df.dtypes)

# Missing values
print("\nMissing values per column:")
print(df.isnull().sum().head(20))

# Basic statistics for numeric columns
print("\nDescriptive statistics:")
st.write(df.head())


# Part 2: Data Cleaning and Preparation

# Convert publish_time to datetime
df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")

# Extract year
df["year"] = df["publish_time"].dt.year

# Fill missing abstracts/titles with empty string
df["abstract"] = df["abstract"].fillna("")
df["title"] = df["title"].fillna("")

# Create word counts
df["abstract_word_count"] = df["abstract"].apply(lambda x: len(str(x).split()))
df["title_word_count"] = df["title"].apply(lambda x: len(str(x).split()))

# Optionally drop rows missing essential info
df_clean = df.dropna(subset=["title", "publish_time"])
print("Shape after cleaning:", df_clean.shape)

import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud

# 1. Publications by year
year_counts = df_clean["year"].value_counts().sort_index()

plt.bar(year_counts.index, year_counts.values)
plt.xlabel("Year")
plt.ylabel("Number of publications")
plt.title("Publications by Year")
plt.show()

# 2. Top journals
top_journals = df_clean["journal"].fillna("<Unknown>").value_counts().head(20)

plt.figure(figsize=(10,6))
top_journals.sort_values().plot(kind="barh")
plt.title("Top 20 Journals")
plt.show()

# 3. Most frequent words in titles
all_words = " ".join(df_clean["title"].tolist()).lower().split()
stopwords = {"the","and","for","with","from","this","that","are","was","using","study","studies"}
filtered_words = [w.strip(".,:;()[]{}") for w in all_words if w not in stopwords and len(w)>2]

word_freq = Counter(filtered_words).most_common(30)
print("Top 30 words in titles:\n", word_freq)

# Word cloud
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(filtered_words))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Titles")
plt.show()

# 4. Source distribution
if "source_x" in df_clean.columns:
    top_sources = df_clean["source_x"].fillna("<Unknown>").value_counts().head(20)
    plt.figure(figsize=(10,6))
    top_sources.sort_values().plot(kind="barh")
    plt.title("Top Sources")
    plt.show()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df["year"] = df["publish_time"].dt.year
    return df

df = load_data()

# Year filter
min_year, max_year = int(df["year"].min()), int(df["year"].max())
year_range = st.slider("Select year range", min_year, max_year, (2020, 2021))

filtered = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]

# Publications over time
year_counts = filtered["year"].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(year_counts.index, year_counts.values)
ax.set_title("Publications by Year")
st.pyplot(fig)

# Top journals
top_journals = filtered["journal"].fillna("<Unknown>").value_counts().head(10)
st.bar_chart(top_journals)

# Show data sample
st.subheader("Data sample")
st.write(filtered.head(20))
