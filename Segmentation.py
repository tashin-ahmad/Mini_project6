import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

#title
st.set_page_config(page_title="K-Means Clustering", layout="centered", initial_sidebar_state="expanded")

#page styling
st.title("KMeans clustering project")
st.write("Clustering is an unsupervised machine learning technique that groups similar data points together based on their features.")

#data load
df = pd.read_csv("Segmentation.csv")

#data preview
with st.expander("Data preview"):
    st.dataframe(df)

x  = df[["Age","Income"]]

#slider
k = st.slider("Enter number of clusters", min_value=2, max_value=5, value=3)
model = KMeans(n_clusters = k, random_state=42, n_init = 10)

df["cluster"] = model.fit_predict(x)

st.subheader("Clustered Data")
st.dataframe(df)

st.subheader("Cluster Centers")

centers = pd.DataFrame(model.cluster_centers_, columns = ["Age", "Income"])
st.dataframe(df)

st.subheader("Customer Clusters Graph")

fig,ax = plt.subplots(figsize=(6,3))
scatter = ax.scatter(df["Age"], df["Income"],c=df["cluster"], cmap = "viridis")
ax.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], marker = "*" , color = "red", s=100, label = "centroids")
ax.legend()

ax.set_title("K-Means Clustering")
ax.set_xlabel("Age")
ax.set_ylabel("Income")
ax.grid(True)
st.pyplot(fig)