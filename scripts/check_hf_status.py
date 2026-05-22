"""Check what's running on Hugging Face."""
from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()
print(f"User: {user['name']}")
print()

# Spaces
spaces = list(api.list_spaces(author="bshepp"))
print(f"Spaces ({len(spaces)}):")
for s in spaces:
    rt = getattr(s, "runtime", None)
    hw = getattr(s, "hardware", None)
    sdk = getattr(s, "sdk", None)
    print(f"  {s.id} | sdk={sdk} | hardware={hw} | runtime={rt}")

print()

# Inference endpoints
endpoints = api.list_inference_endpoints()
print(f"Inference Endpoints ({len(endpoints)}):")
for ep in endpoints:
    print(f"  {ep.name}")
    print(f"    status: {ep.status}")
    print(f"    model: {getattr(ep, 'repository', '?')}")
    print(f"    instance: {getattr(ep, 'instance_type', '?')}")
    print(f"    url: {getattr(ep, 'url', '?')}")

print()

# Models (check if vesuvius model exists)
models = list(api.list_models(author="bshepp"))
print(f"Models ({len(models)}):")
for m in models:
    print(f"  {m.id}")
