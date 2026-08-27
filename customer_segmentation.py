import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load customer data
data = pd.read_csv("customer_data.csv")

# Select features for customer segmentation
features = data[["Annual_Income", "Spending_Score", "Purchase_Frequency"]]

# Create the K-Means model
kmeans = KMeans(n_clusters=4, random_state=42)

# Perform clustering
data["Customer_Segment"] = kmeans.fit_predict(features)

# Display customers with their segments
print("\nCustomer Segmentation Results:")
print(data)

# Visualize customer segments
plt.scatter(
    data["Annual_Income"],
    data["Spending_Score"],
    c=data["Customer_Segment"]
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.show()