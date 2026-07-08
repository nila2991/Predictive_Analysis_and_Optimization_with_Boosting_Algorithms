import os
import requests
import pandas as pd


def download_data():
    # Create data directory
    if not os.path.exists('../data'):
        os.mkdir('../data')

    # Download data if it is unavailable
    if 'insurance.csv' not in os.listdir('../data'):
        url = "https://www.dropbox.com/scl/fi/r5033u0e89bpjrk3n9snx/insurance.csv?rlkey=8sv6cnesc6kkqmu6jrizvn9ux&dl=1"
        r = requests.get(url, allow_redirects=True)
        open('../data/insurance.csv', 'wb').write(r.content)


# Your solution starts here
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