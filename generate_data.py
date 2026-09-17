import pandas as pd
import numpy as np
import random

print("Generating synthetic historical quotes dataset...")

np.random.seed(42)
n_samples = 2000

project_types = ['Web App', 'Mobile App', 'API Integration', 'Cloud Migration']
client_sizes = ['Startup', 'SMB', 'Enterprise']

data = {
    'Project_Type': np.random.choice(project_types, n_samples),
    'Estimated_Hours': np.random.randint(50, 1000, n_samples),
    'Senior_Developer_Count': np.random.randint(0, 5, n_samples),
    'Junior_Developer_Count': np.random.randint(1, 10, n_samples),
    'Client_Size': np.random.choice(client_sizes, n_samples)
}

df = pd.DataFrame(data)

# Logic for Base Cost
hourly_rate_senior = 100
hourly_rate_junior = 50

# Introduce some correlation based on project type and client size
multiplier_pt = {'Web App': 1.0, 'Mobile App': 1.2, 'API Integration': 0.9, 'Cloud Migration': 1.5}
multiplier_cs = {'Startup': 0.8, 'SMB': 1.0, 'Enterprise': 1.3}

base_costs = []
for index, row in df.iterrows():
    # Roughly distribute hours based on developer count
    total_devs = max(1, row['Senior_Developer_Count'] + row['Junior_Developer_Count'])
    senior_ratio = row['Senior_Developer_Count'] / total_devs
    
    total_senior_hours = row['Estimated_Hours'] * senior_ratio
    total_junior_hours = row['Estimated_Hours'] - total_senior_hours
    
    cost = (total_senior_hours * hourly_rate_senior) + (total_junior_hours * hourly_rate_junior)
    
    # Apply multipliers
    cost *= multiplier_pt[row['Project_Type']]
    cost *= multiplier_cs[row['Client_Size']]
    
    # Add some noise (random variation in real life negotiations)
    noise = np.random.normal(0, cost * 0.1) # 10% std dev
    
    final_price = cost + noise
    base_costs.append(round(final_price, 2))

df['Actual_Quoted_Price'] = base_costs

output_file = 'historical_quotes.csv'
df.to_csv(output_file, index=False)
print(f"Data generated successfully: {output_file} ({n_samples} records)")
