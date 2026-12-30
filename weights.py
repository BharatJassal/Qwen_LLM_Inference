from safetensors import safe_open
import json

with safe_open("model/model.safetensors", framework="pt",) as f: 
   for key in f.keys():
      print(key, f.get_tensor(key).shape)

with open("model/config.json", "r") as f:
    config = json.load(f)

for key, value in config.items():
    print(f"{key}: {value}")
