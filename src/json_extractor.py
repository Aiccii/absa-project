import json
import random


with open("../data/test_samples_restaurants.json", "r") as f:
    data = json.load(f)

samples = data["test_samples"]

random_samples = random.sample(samples, 50)

with open("../data/random_50_samples.json", "w") as f:
    json.dump({"test_samples": random_samples}, f, indent=2)

print("50 random samples saved to 'random_50_samples.json'")
