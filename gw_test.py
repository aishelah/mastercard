import json, urllib.request
url = "http://127.0.0.1:8080/authorize"
with open("data/sophisticated/auth_events.jsonl", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 1000: break
        req = urllib.request.Request(url, data=line.encode(), headers={"content-type": "application/json"})
        urllib.request.urlopen(req).read()
print(urllib.request.urlopen("http://127.0.0.1:8080/metrics").read().decode())