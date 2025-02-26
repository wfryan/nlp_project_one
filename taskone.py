import nltk
import pandas as pd

trueData = pd.read_csv("./archive/true.csv")
print(trueData)


fakeData = pd.read_csv("./archive/fake.csv")
print(fakeData)