import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.set_page_config(page_title="Customer Segmentation - KMeans", layout="wide")


@st.cache_data
def load_data(path="Mall_Customers.csv"):
    df = pd.read_csv(path)
    return df


def compute_elbow(X, k_max=10):
    inertias = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    return inertias


def train_kmeans(X, k):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    return km


def centroid_labels(centroids, income_mean, spend_mean):
    labels = []
    for c in centroids:
        inc, sp = c[0], c[1]
        if inc >= income_mean and sp >= spend_mean:
            labels.append("High Income – High Spending")
        elif inc >= income_mean and sp < spend_mean:
            labels.append("High Income – Low Spending")
        elif inc < income_mean and sp >= spend_mean:
            labels.append("Low Income – High Spending")
        elif inc < income_mean and sp < spend_mean:
            labels.append("Low Income – Low Spending")
        else:
            labels.append("Average Customers")
    return labels


def business_suggestion(seg_name):
    mapping = {
        "High Income – High Spending": "Premium customer — offer loyalty rewards and premium products.",
        "High Income – Low Spending": "Upsell opportunities — targeted promotions and bundles.",
        "Low Income – High Spending": "Value offerings and retention — discounts on frequently bought items.",
        "Low Income – Low Spending": "Cost-conscious — consider low-cost product lines and promotions.",
        "Average Customers": "General engagement — newsletters and seasonal offers."
    }
    return mapping.get(seg_name, "Consider personalized marketing campaigns.")


def plot_elbow(inertias):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(inertias) + 1), inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method For Optimal k")
    ax.grid(True)
    return fig


def plot_clusters(X, labels, centroids):
    fig, ax = plt.subplots()
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=50, alpha=0.7)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", s=200, marker="X")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.set_title("Customer Segments")
    return fig


def main():
    st.title("Customer Segmentation Using K-Means Clustering")
    st.markdown(
        """
        This is a simple customer segmentation demo using the Mall Customers dataset.
        Group customers by `Annual Income (k$)` and `Spending Score (1-100)` using K-Means.
        """
    )

    df = load_data()

    menu = st.sidebar.radio("Navigation", ["Home", "Dataset", "Elbow Method", "Customer Segmentation", "New Customer Prediction"])

    if menu == "Home":
        st.header("Home")
        st.subheader("Project overview")
        st.write("Total customers:", df.shape[0])
        # default clusters
        st.write("Default clusters: 5 (adjustable in Elbow Method)")

    if menu == "Dataset":
        st.header("Dataset")
        st.write("First few rows")
        st.dataframe(df.head())
        st.write("Dataset info")
        buffer = []
        buffer.append(f"Rows: {df.shape[0]}")
        buffer.append(f"Columns: {df.shape[1]}")
        st.write(" | ".join(buffer))
        st.write("Missing values:")
        st.write(df.isnull().sum())

    if menu == "Elbow Method":
        st.header("Elbow Method")
        st.write("We use `Annual Income (k$)` and `Spending Score (1-100)` for clustering.")
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
        inertias = compute_elbow(X, k_max=10)
        fig = plot_elbow(inertias)
        st.pyplot(fig)
        st.write("Select number of clusters to use for modeling:")
        k = st.slider("Number of clusters (k)", min_value=2, max_value=10, value=5)
        st.write("Selected k:", k)
        # store k in session state for reuse
        st.session_state["k"] = k

    if menu == "Customer Segmentation":
        st.header("Customer Segmentation")
        k = st.session_state.get("k", 5)
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
        km = train_kmeans(X, k)
        labels = km.predict(X)
        centroids = km.cluster_centers_

        income_mean = X[:, 0].mean()
        spend_mean = X[:, 1].mean()
        seg_names = centroid_labels(centroids, income_mean, spend_mean)

        # map numeric labels to names
        name_map = {i: seg_names[i] for i in range(len(seg_names))}
        df_display = df.copy()
        df_display["Cluster"] = labels
        df_display["Segment"] = df_display["Cluster"].map(name_map)

        st.write("Segments summary:")
        st.dataframe(df_display[["CustomerID", "Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)", "Cluster", "Segment"]].head(200))

        fig = plot_clusters(X, labels, centroids)
        st.pyplot(fig)

        st.write("Cluster centroids and assigned names:")
        centroid_df = pd.DataFrame(centroids, columns=["Annual Income (k$)", "Spending Score (1-100)"])
        centroid_df["Segment"] = seg_names
        st.table(centroid_df)

    if menu == "New Customer Prediction":
        st.header("New Customer Prediction")
        k = st.session_state.get("k", 5)
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
        km = train_kmeans(X, k)
        centroids = km.cluster_centers_
        income_mean = X[:, 0].mean()
        spend_mean = X[:, 1].mean()
        seg_names = centroid_labels(centroids, income_mean, spend_mean)

        col1, col2 = st.columns(2)
        with col1:
            income = st.number_input("Annual Income (k$)", min_value=0.0, value=50.0)
        with col2:
            score = st.number_input("Spending Score (1-100)", min_value=0.0, max_value=100.0, value=50.0)

        if st.button("Find Customer Segment"):
            new_X = np.array([[income, score]])
            cluster = int(km.predict(new_X)[0])
            seg_name = seg_names[cluster]
            suggestion = business_suggestion(seg_name)
            st.success(f"Customer Segment: {seg_name}")
            st.info(suggestion)


if __name__ == "__main__":
    main()
