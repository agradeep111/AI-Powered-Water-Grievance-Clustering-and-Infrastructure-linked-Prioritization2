from data_generator import generate_data
from models.nlp_classifier import process_text
from models.clustering import create_clusters
from models.moran_analysis import calculate_moran
from models.risk_model import train_model
from gis_map import create_map

import pandas as pd
import os


def main():

    print("=" * 60)
    print("JalGrievanceAI Started")
    print("=" * 60)

    # Step 1
    print("\n[1/7] Generating Complaint Data...")
    data = generate_data()

    print(f"Records Generated: {len(data):,}")
    print(data.head())

    # Step 2
    print("\n[2/7] NLP Processing (TF-IDF)...")

    if "Complaint_Text" in data.columns:
        tfidf_matrix = process_text(data)
        print("TF-IDF Matrix Shape:", tfidf_matrix.shape)
    else:
        print("Complaint_Text column not found. NLP skipped.")

    # Step 3
    print("\n[3/7] DBSCAN Clustering...")

    data = create_clusters(data)

    print("Unique Clusters Found:",
          data["Cluster_ID"].nunique())

    print(data["Cluster_ID"].value_counts().head())

    # Step 4
    print("\n[4/7] Moran's I Analysis...")

    try:
        moran_value = calculate_moran(data)
        print("Moran's I =", round(moran_value, 4))
    except Exception as ex:
        print("Moran Analysis Failed")
        print(ex)

    # Step 5
    print("\n[5/7] Random Forest Risk Model...")

    try:

        features = [
            "Latitude",
            "Longitude"
        ]

        X = data[features]

        # Dummy target for testing
        y = (
            data["Latitude"] * 10
            + data["Longitude"]
        )

        model = train_model(X, y)

        print("Random Forest Training Completed")

    except Exception as ex:
        print("Random Forest Failed")
        print(ex)

    # Step 6
    print("\n[6/7] Creating GIS Map...")

    try:
        os.makedirs("outputs", exist_ok=True)

        create_map(data)

        print("GIS Map Created")

    except Exception as ex:
        print("GIS Map Failed")
        print(ex)

    # Step 7
    print("\n[7/7] Exporting Results...")

    try:

        output_file = "outputs/complaint_output.xlsx"

        data.to_excel(
            output_file,
            index=False
        )

        print("Excel Exported:")
        print(output_file)

    except Exception as ex:
        print("Excel Export Failed")
        print(ex)

    print("\n")
    print("=" * 60)
    print("JalGrievanceAI Completed Successfully")
    print("=" * 60)


if __name__ == "__main__":
    main()