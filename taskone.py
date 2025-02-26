import nltk
import pandas as pd
import preprocess_wfryan.py
trueData = pd.read_csv("./archive/true.csv")
print(trueData)


fakeData = pd.read_csv("./archive/fake.csv")
print(fakeData)

