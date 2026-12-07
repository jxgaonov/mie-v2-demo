import json
from pathlib import Path

root = Path(r"D:\MIE2.0\code\demo\mie-v2-demo\data\tasks\e3809347-345c-428d-96e7-d3f6bb710325")


def load(name):
    matches = list(root.glob(name + "-*.json")) + list(root.glob(name + ".json"))
    body = json.loads(matches[0].read_text(encoding="utf-8"))
    return body


ocr = load("OCR")
extract = load("EXTRACT")
vlm = load("FIELD_VLM")
verify = load("VERIFY")
final = load("FINALIZE")

docs = (ocr.get("payload") or {}).get("documents") or []
print("OCR_DOCS", len(docs), "file_chars", sum(path.stat().st_size for path in root.glob("OCR-*.json")))
for doc in docs:
    blocks = doc.get("blocks") or []
    print("BLOCKS", len(blocks), "EXCLUDED", len(doc.get("excluded_blocks") or []))
    for block in blocks:
        text = (block.get("text") or "").replace("\n", " ")
        print(f"  {block.get('score')} {text[:80]}")

labels = (extract.get("payload") or {}).get("labels") or []
for label in labels:
    route = label.get("route") or {}
    print("ROUTE", route.get("entry"), route.get("vlm_reason"), route.get("reason_codes"))
    print("CANDIDATES", len(label.get("candidates") or []))

observations = (vlm.get("payload") or {}).get("observations") or []
print("VLM_STATUS", vlm.get("status"), vlm.get("reason"), "obs", len(observations))
for item in observations:
    if item.get("trigger") or item.get("outcome") or item.get("key"):
        print(" ", {key: item.get(key) for key in ("label_id", "trigger", "outcome", "dispatch_state", "dispatch_reason", "key", "value", "returned_fields", "adopted_fields")})

resolved = (verify.get("payload") or {}).get("resolved") or {}
for label_id, fields in resolved.items():
    print("VERIFY", label_id)
    for field in fields:
        print(" ", field.get("key"), field.get("status"), field.get("value"), field.get("reason"))

response = (final.get("payload") or {}).get("response") or {}
print("FINAL_RESPONSE_CHARS", len(json.dumps(response, ensure_ascii=False)))
print("FINAL_FILE_CHARS", next(root.glob("FINALIZE-*.json")).stat().st_size)
print("OCR_FILE", next(root.glob("OCR-*.json")).stat().st_size)
print("EXTRACT_FILE", next(root.glob("EXTRACT-*.json")).stat().st_size)
print("VLM_FILE", next(root.glob("FIELD_VLM-*.json")).stat().st_size)
