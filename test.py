import requests

url = "http://127.0.0.1:8000/api/generate"
headers = {
    "Content-Type": "application/json",
    "API-KEY": "twój_api_key"
}
data = {
    "prompt": "Opisz mi Wrocław",
    "prefer_local": True
}

r = requests.post(url, json=data, headers=headers)
print(r.json())
