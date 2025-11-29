import requests
from langfuse import get_client, observe
from dotenv import load_dotenv

@observe
def call_generate(url, json, headers):
    return requests.post(url=url, json=json, headers=headers)

@observe
def runNtimes(n, url, json, headers):
    for i in range(10):
        resp = call_generate(url, json, headers)
        print(resp.status_code)
    return True


# ----------------------------------------------

# loading envinorment variables
load_dotenv()
langfuse = get_client()

# creating query 
query = "Tell me something about London."

url = "http://127.0.0.1:8000/api/generate"

headers = {
    "Content-Type": "application/json",
    "API-KEY": "twój_api_key"
}
data = {
    "prompt": query,
    "prefer_local": True
}

# seding request to generate
print(runNtimes(10, url, data, headers))