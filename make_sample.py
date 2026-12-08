import json
from src.preprocessing import load_raw, clean_training_frame

df = clean_training_frame(load_raw())
rows = df[df["Label"] == "DoS Hulk"].drop(columns="Label").head(2)

with open("sample_request.json", "w") as f:
    json.dump({"flows": json.loads(rows.to_json(orient="records"))}, f, indent=2)

print("True labels:", df["Label"].head(2).tolist())