import os
import requests
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# =====================================
# STAGE 1: Data Ingestion & Initial EDA
# =====================================

def download_data():
    # Create data directory
    if not os.path.exists('../data'):
        os.mkdir('../data')

    # Download data if it is unavailable
    if 'insurance.csv' not in os.listdir('../data'):
        url = "https://www.dropbox.com/scl/fi/r5033u0e89bpjrk3n9snx/insurance.csv?rlkey=8sv6cnesc6kkqmu6jrizvn9ux&dl=1"
        r = requests.get(url, allow_redirects=True)
        open('../data/insurance.csv', 'wb').write(r.content)


download_data()
insurance = pd.read_csv('../data/insurance.csv')
#print(insurance.tail(n=3))

new_insurance = insurance.drop_duplicates()
new_insurance_shape = new_insurance.shape
new_insurance_info = {
    'numerical': [],
    'categorical': [],
    'shape': []
}
data_type = new_insurance.dtypes.values
data_columns = new_insurance.columns.values
for i in range(new_insurance.shape[1]):
    if(data_type[i] == 'int64' or data_type[i] == 'float64'):
        new_insurance_info['numerical'] += [data_columns[i]]
    else:
        new_insurance_info['categorical'] += [data_columns[i]]
new_insurance_info['shape'] = [new_insurance_shape[0], new_insurance_shape[1]]
print(new_insurance_info)

# =======================================================
# STAGE 2: Outlier Detection & Multi-Phase Data Splitting
# =======================================================

mu = new_insurance.loc[:, 'charges'].mean()
sigma = new_insurance.loc[:, 'charges'].std()
new_insurance.loc[:, 'new_charges'] = np.abs((new_insurance.loc[:, 'charges'] - mu) / sigma)

threshold = 3
data_without_outliers = new_insurance[new_insurance.loc[:, 'new_charges'] < threshold]
data_without_outliers = data_without_outliers.drop(columns = ['new_charges'])
data_without_outliers_shape = data_without_outliers.shape

Y = data_without_outliers['charges']
X = data_without_outliers.drop(columns = ['charges'])
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=.2, shuffle=True, random_state=10)
X_train_train, X_train_val, Y_train_train, Y_train_val = train_test_split(X_train, Y_train, test_size=.2, shuffle=True, random_state=10)

data_shape = {
    'all': [],
    'train': [],
    'validation': [],
    'test': []
}
data_shape['all'] = [data_without_outliers_shape[0], data_without_outliers_shape[1]]
data_shape['train'] = [X_train_train.shape, Y_train_train.shape]
data_shape['validation'] = [X_train_val.shape, Y_train_val.shape]
data_shape['test'] = [X_test.shape, Y_test.shape]
print(data_shape)
