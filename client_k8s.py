import json
import sys
import urllib.request
import uuid

BASE_URL = sys.argv[1].rstrip("/")
TOTAL_REQUESTS = 20
TEST_ID = uuid.uuid4().hex[:8]

payload = {
    "type": "M",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500,
    "torque": 40.0,
    "tool_wear": 100
}

success = 0
failed = 0

print(f"Identifiant du test : {TEST_ID}")
print("-" * 60)

for i in range(1, TOTAL_REQUESTS + 1):
    try:
        request = urllib.request.Request(
            f"{BASE_URL}/predict?test_id={TEST_ID}&request={i}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connection": "close"
            },
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=15) as response:
            result = json.loads(response.read())

            print(
                f"Requete {i:02d} | "
                f"HTTP {response.status} | "
                f"Prediction : {result['prediction']} | "
                f"Version : {result['model_version']}"
            )

            if response.status == 200:
                success += 1
            else:
                failed += 1

    except Exception as error:
        failed += 1
        print(f"Requete {i:02d} | Erreur : {error}")

print("-" * 60)
print(f"Total    : {TOTAL_REQUESTS}")
print(f"Reussies : {success}")
print(f"Echouees : {failed}")
print(f"Taux     : {success / TOTAL_REQUESTS * 100:.2f}%")

sys.exit(0 if failed == 0 else 1)