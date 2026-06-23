!pip install gensim transformers

import gensim.downloader as api
from transformers import pipeline

m = api.load("glove-wiki-gigaword-100")
word = input("Enter a word: ")

print("Similar words:", m.most_similar(word, topn=5))

gen = pipeline("text-generation", model="gpt2")
print(gen(f"Write about {word}", max_length=50)[0]["generated_text"])
