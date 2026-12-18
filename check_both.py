import urllib.request, json

resp = urllib.request.urlopen('http://localhost:8000/health', timeout=5)
d = json.loads(resp.read())
print('BACKEND LIVE')
print('inference_ready_count:', d.get('inference_ready_count'))
print('tf_worker_available:', d.get('tf_worker_available'))

resp2 = urllib.request.urlopen('http://localhost:8501', timeout=5)
print('STREAMLIT LIVE:', resp2.status)
