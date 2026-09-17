import pandas as pd
import numpy as np

print("Generating synthetic historical quotes dataset...")

np.random.seed(42)
n_samples = 2000

project_types = ['Web App', 'Mobile App', 'API Integration', 'Cloud Migration']
client_sizes = ['Startup', 'SMB', 'Enterprise']
urgencies = ['Standard', 'Rush', 'Urgent']
relationships = ['New Client', 'Repeat Client', 'Long-term Partner']
regions = ['North America', 'Europe', 'Asia', 'Other']

data = {
    'Project_Type': np.random.choice(project_types, n_samples),
    'Estimated_Hours': np.random.randint(50, 1000, n_samples),
    'Senior_Developer_Count': np.random.randint(0, 5, n_samples),
    'Junior_Developer_Count': np.random.randint(1, 10, n_samples),
    'Client_Size': np.random.choice(client_sizes, n_samples),
    'Project_Urgency': np.random.choice(urgencies, n_samples, p=[0.6, 0.3, 0.1]),
    'Client_Relationship': np.random.choice(relationships, n_samples),
    'Client_Region': np.random.choice(regions, n_samples),
    'Post_Launch_Support': np.random.choice([True, False], n_samples)
}

df = pd.DataFrame(data)

hourly_rate_senior = 100
hourly_rate_junior = 50

multiplier_pt = {'Web App': 1.0, 'Mobile App': 1.2, 'API Integration': 0.9, 'Cloud Migration': 1.5}
multiplier_cs = {'Startup': 0.8, 'SMB': 1.0, 'Enterprise': 1.3}
multiplier_urgency = {'Standard': 1.0, 'Rush': 1.3, 'Urgent': 1.8}
multiplier_rel = {'New Client': 1.1, 'Repeat Client': 0.95, 'Long-term Partner': 0.85}
multiplier_reg = {'North America': 1.2, 'Europe': 1.0, 'Asia': 0.7, 'Other': 0.9}

base_costs = []
for index, row in df.iterrows():
    total_devs = max(1, row['Senior_Developer_Count'] + row['Junior_Developer_Count'])
    senior_ratio = row['Senior_Developer_Count'] / total_devs
    
    total_senior_hours = row['Estimated_Hours'] * senior_ratio
    total_junior_hours = row['Estimated_Hours'] - total_senior_hours
    
    cost = (total_senior_hours * hourly_rate_senior) + (total_junior_hours * hourly_rate_junior)
    
    cost *= multiplier_pt[row['Project_Type']]
    cost *= multiplier_cs[row['Client_Size']]
    cost *= multiplier_urgency[row['Project_Urgency']]
    cost *= multiplier_rel[row['Client_Relationship']]
    cost *= multiplier_reg[row['Client_Region']]
    
    if row['Post_Launch_Support']:
        cost += (cost * 0.20) # 20% premium for support
    
    noise = np.random.normal(0, cost * 0.08) # 8% std dev
    
    final_price = cost + noise
    base_costs.append(round(final_price, 2))

df['Actual_Quoted_Price'] = base_costs

output_file = 'historical_quotes.csv'
df.to_csv(output_file, index=False)
print(f"Data generated successfully: {output_file} ({n_samples} records)")
