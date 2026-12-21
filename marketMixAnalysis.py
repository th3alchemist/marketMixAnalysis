from datetime import datetime

import pandas as pd
from matplotlib import pyplot as plt
from numpy import ma
from scipy.stats.mstats import winsorize
import seaborn as sns


def print_section_break():
  print("\n" +
         "====================================" +
        "\n")

def generate_statistics(df, column):
  mean = ma.mean(df[column])
  median = ma.median(df[column])
  mode = df[column].mode()[0]
  std = ma.std(df[column])

  print(f"{column} mean: {mean}")
  print(f"{column} median: {median}")
  print(f"{column} mode: {mode}")
  print(f"{column} std: {std}")
  print_section_break()

  df[column].plot(kind='box')
  plt.show()

marketing_df = pd.read_csv("marketing_data.csv")

#1. After importing the data, examine variables such as Dt_Customer and Income to verify their accurate importation.

#check to see if dates are valid, if not mark a flag as null
marketing_df['Valid_dt'] = pd.to_datetime(marketing_df['Dt_Customer'], format='%m/%d/%y', errors='coerce')

#2. There are missing income values for some customers. Conduct missing value imputation, considering that customers with similar education and marital status tend to have comparable yearly incomes, on average. It may be necessary to cleanse the data before proceeding. Specifically, scrutinize the categories of education and marital status for data cleaning.

#fill null values in Income column
null_val_df = marketing_df.isnull().sum()

marketing_df['Age'] = datetime.now().year - marketing_df['Year_Birth']
marketing_df['Income'] = marketing_df['Income'].astype(str).str.replace(r'[$,]', '', regex=True).astype(float)


marketing_df['Income_Factor'] = marketing_df['Income'].map(float) / marketing_df['Age']
marketing_df.loc[marketing_df['Income'].isnull(), 'Income'] = marketing_df['Age'] * marketing_df['Income_Factor'].mean()


#3. Create variables to represent the total number of children, age, and total spending.
# Derive the total purchases from the number of transactions across the three channels.

marketing_df['Kids'] = marketing_df['Kidhome'] + marketing_df['Teenhome']

  #Age column was created in requirement #2

marketing_df['Total_Purchases'] = marketing_df['NumDealsPurchases'] + marketing_df['NumWebPurchases'] + marketing_df['NumCatalogPurchases'] + marketing_df['NumStorePurchases']

#4. Generate box plots and histograms to gain insights into the distributions and identify outliers. Implement outlier treatment as needed.

marketing_df['Age'] = winsorize(marketing_df['Age'], limits=[0.05, 0.05])
marketing_df['Income'] = winsorize(marketing_df['Income'], limits=[0.05, 0.05])

# generate_statistics(marketing_df, 'Age')
# generate_statistics(marketing_df, 'Income')
# generate_statistics(marketing_df, 'Total_Purchases')

#5. Apply ordinal and one-hot encoding based on the various types of categorical variables.

#ordinal encoding
education_mapping = {'Graduation': 2, 'PhD': 4, '2n Cycle': 1, 'Master': 3, 'Basic': 0}
marketing_df['Education_Encoded'] = marketing_df['Education'].replace(education_mapping)

#one-hot encoding
marketing_df = pd.get_dummies(marketing_df, columns=['Marital_Status'])

#6. Generate a heatmap to illustrate the correlation between different pairs of variables.
df = marketing_df[['Education_Encoded', 'Income']]


correlation_matrix = df.corr()
sns.heatmap(df, annot=True, cmap='viridis')
plt.show()

'''
7. Test the following hypotheses:
Older individuals may not possess the same level of technological proficiency and may, therefore, lean toward traditional in-store shopping preferences.
Customers with children likely experience time constraints, making online shopping a more convenient option.
Sales at physical stores may face the risk of cannibalization by alternative distribution channels.
Does the United States significantly outperform the rest of the world in total purchase volumes?
'''


'''
8. Use appropriate visualization to help analyze the following:
Identify the top-performing products and those with the lowest revenue.
Examine if there is a correlation between customers' age and the acceptance rate of the last campaign.
Determine the country with the highest number of customers who accepted the last campaign.
Investigate if there is a discernible pattern in the number of children at home and the total expenditure.
Analyze the educational background of customers who lodged complaints in the last two years.
'''