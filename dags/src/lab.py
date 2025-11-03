import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from kneed import KneeLocator
import pickle
import os
import base64
import numpy as np
from datetime import datetime
import json

# Get Airflow home from environment or use default
AIRFLOW_HOME = os.environ.get('AIRFLOW_HOME', os.path.expanduser('~/airflow'))
DAGS_DIR = os.path.join(AIRFLOW_HOME, 'dags')
DATA_DIR = os.path.join(DAGS_DIR, 'data')
MODEL_DIR = os.path.join(AIRFLOW_HOME, 'model')
REPORTS_DIR = os.path.join(AIRFLOW_HOME, 'reports')


def load_data():
    """
    Loads data from a CSV file, serializes it, and returns the serialized data.

    Returns:
        str: Base64 encoded serialized data.
    """
    df = pd.read_csv(os.path.join(DATA_DIR, "file.csv"))
    serialized_data = pickle.dumps(df)

    return base64.b64encode(serialized_data).decode('utf-8')


def data_preprocessing(data):
    """
    Deserializes data, performs data preprocessing, and returns serialized clustered data.

    Args:
        data (str): Base64 encoded serialized data to be deserialized and processed.

    Returns:
        str: Base64 encoded serialized clustered data.
    """
    serialized_data = base64.b64decode(data.encode('utf-8'))
    df = pickle.loads(serialized_data)

    df = df.dropna()
    clustering_data = df[["BALANCE", "PURCHASES", "CREDIT_LIMIT"]]
    min_max_scaler = MinMaxScaler()
    clustering_data_minmax = min_max_scaler.fit_transform(clustering_data)
    clustering_serialized_data = pickle.dumps(clustering_data_minmax)

    return base64.b64encode(clustering_serialized_data).decode('utf-8')


def build_save_model(data, filename):
    """
    Builds a KMeans clustering model, saves it to a file, and returns SSE values.

    Args:
        data (str): Base64 encoded serialized data for clustering.
        filename (str): Name of the file to save the clustering model.

    Returns:
        list: List of SSE (Sum of Squared Errors) values for different numbers of clusters.
    """
    serialized_data = base64.b64decode(data.encode('utf-8'))
    df = pickle.loads(serialized_data)

    kmeans_kwargs = {"init": "random", "n_init": 10, "max_iter": 300, "random_state": 42, }
    sse = []
    for k in range(1, 50):
        kmeans = KMeans(n_clusters=k, **kmeans_kwargs)
        kmeans.fit(df)
        sse.append(kmeans.inertia_)

    os.makedirs(MODEL_DIR, exist_ok=True)
    output_path = os.path.join(MODEL_DIR, filename)

    with open(output_path, 'wb') as f:
        pickle.dump(kmeans, f)

    return sse


def load_model_elbow(filename, sse):
    """
    Loads a saved KMeans clustering model and determines the number of clusters using the elbow method.

    Args:
        filename (str): Name of the file containing the saved clustering model.
        sse (list): List of SSE values for different numbers of clusters.

    Returns:
        int: The predicted cluster.
    """
    output_path = os.path.join(MODEL_DIR, filename)

    with open(output_path, 'rb') as f:
        loaded_model = pickle.load(f)

    df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    kl = KneeLocator(
        range(1, 50), sse, curve="convex", direction="decreasing"
    )

    print(f"Optimal no. of clusters: {kl.elbow}")

    predictions = loaded_model.predict(df)

    return int(predictions[0])


def data_quality_check():
    """
    Performs data quality checks on the input data.

    Returns:
        dict: Data quality metrics
    """
    df = pd.read_csv(os.path.join(DATA_DIR, "file.csv"))

    quality_report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "timestamp": datetime.now().isoformat()
    }

    return quality_report


def generate_cluster_summary():
    """
    Generates a summary of the clustering results.

    Returns:
        dict: Cluster summary statistics
    """
    # Load the original data and model
    df = pd.read_csv(os.path.join(DATA_DIR, "file.csv"))
    df = df.dropna()
    clustering_data = df[["BALANCE", "PURCHASES", "CREDIT_LIMIT"]]

    # Normalize the data
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(clustering_data)

    # Load the saved model
    model_path = os.path.join(MODEL_DIR, "model.sav")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # Get cluster assignments
    clusters = model.predict(data_normalized)

    # Calculate cluster statistics
    df['Cluster'] = clusters
    cluster_summary = {}

    for cluster_id in range(model.n_clusters):
        cluster_data = df[df['Cluster'] == cluster_id]
        cluster_summary[f"cluster_{cluster_id}"] = {
            "size": len(cluster_data),
            "percentage": len(cluster_data) / len(df) * 100,
            "avg_balance": float(cluster_data['BALANCE'].mean()),
            "avg_purchases": float(cluster_data['PURCHASES'].mean()),
            "avg_credit_limit": float(cluster_data['CREDIT_LIMIT'].mean())
        }

    return cluster_summary


def evaluate_model_performance(n_clusters=10):
    """
    Evaluates the clustering model performance using various metrics.

    Args:
        n_clusters: Number of clusters to evaluate

    Returns:
        dict: Model evaluation metrics
    """
    # Load and prepare data
    df = pd.read_csv(os.path.join(DATA_DIR, "file.csv"))
    df = df.dropna()
    clustering_data = df[["BALANCE", "PURCHASES", "CREDIT_LIMIT"]]

    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(clustering_data)

    # Train model with specified clusters
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(data_normalized)

    # Calculate metrics
    silhouette_avg = silhouette_score(data_normalized, clusters)
    davies_bouldin = davies_bouldin_score(data_normalized, clusters)
    inertia = kmeans.inertia_

    evaluation_metrics = {
        "n_clusters": n_clusters,
        "silhouette_score": float(silhouette_avg),
        "davies_bouldin_score": float(davies_bouldin),
        "inertia": float(inertia),
        "evaluation_timestamp": datetime.now().isoformat()
    }

    return evaluation_metrics


def save_evaluation_report(quality_metrics, cluster_summary, model_metrics):
    """
    Saves the evaluation report to a file.

    Args:
        quality_metrics: Data quality metrics
        cluster_summary: Cluster summary statistics
        model_metrics: Model evaluation metrics

    Returns:
        str: Path to the saved report
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Create report
    report = {
        "data_quality": quality_metrics,
        "cluster_summary": cluster_summary,
        "model_evaluation": model_metrics,
        "report_generated_at": datetime.now().isoformat()
    }

    # Save as JSON
    report_filename = f"clustering_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path = os.path.join(REPORTS_DIR, report_filename)

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"Report saved to: {report_path}")
    return report_path