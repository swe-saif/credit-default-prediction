#!/usr/bin/env bash
# End-to-end tests against the running Docker Compose stack (used by .github/workflows/integration-e2e.yml).
# Every request goes through the real containers: browser path = frontend (Nginx) -> backend-php -> ml-service.
#   Usage: bash tests/e2e/e2e.sh [UI_URL] [API_URL]
set -euo pipefail

UI="${1:-http://localhost:8081}"
API="${2:-http://localhost:8080}"
EMAIL="e2e-$(date +%s)-$RANDOM@example.com"
PASS=0

check() {  # check "<description>" <condition-command...>
  local name="$1"; shift
  if "$@"; then echo "PASS  $name"; PASS=$((PASS + 1)); else echo "FAIL  $name"; exit 1; fi
}
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1], {}, {'d': d}))" "$1"; }
status() { curl -s -o /dev/null -w "%{http_code}" "$@"; }

echo "== UI and health"
check "UI index page is served"                [ "$(curl -fsS "$UI/" | grep -c '<app-root')" -ge 1 ]
check "API health via Nginx proxy"             [ "$(curl -fsS "$UI/api/health" | json "d['status']")" = "ok" ]
check "PHP reaches the ML service"             [ "$(curl -fsS "$API/api/health" | json "d['ml_service']")" = "ok" ]

echo "== CORS"
PREFLIGHT=$(curl -s -i -X OPTIONS "$API/api/predictions" -H "Origin: http://localhost" -H "Access-Control-Request-Method: POST")
check "preflight allowed for the configured origin" grep -qi "access-control-allow-origin: http://localhost" <<<"$PREFLIGHT"

echo "== User registration and login"
REG=$(curl -fsS -X POST "$API/api/auth/register" -H "Content-Type: application/json" \
      -d "{\"name\":\"E2E User\",\"email\":\"$EMAIL\",\"password\":\"secret123\"}")
check "register returns a token"              [ -n "$(json "d['token']" <<<"$REG")" ]
check "duplicate email is rejected (409)"     [ "$(status -X POST "$API/api/auth/register" -H "Content-Type: application/json" -d "{\"name\":\"x\",\"email\":\"$EMAIL\",\"password\":\"secret123\"}")" = "409" ]
check "wrong password is rejected (401)"      [ "$(status -X POST "$API/api/auth/login" -H "Content-Type: application/json" -d "{\"email\":\"$EMAIL\",\"password\":\"wrong-pass\"}")" = "401" ]
TOKEN=$(curl -fsS -X POST "$UI/api/auth/login" -H "Content-Type: application/json" \
        -d "{\"email\":\"$EMAIL\",\"password\":\"secret123\"}" | json "d['token']")
check "login through the UI origin returns a token" [ -n "$TOKEN" ]
AUTH=(-H "Authorization: Bearer $TOKEN")
check "current user is returned"              [ "$(curl -fsS "$API/api/auth/me" "${AUTH[@]}" | json "d['user']['email']")" = "$EMAIL" ]

echo "== Record catalog: listing and details"
LIST=$(curl -fsS "$UI/api/applicants?page=1&per_page=5")
check "catalog holds the 200 dataset applicants" [ "$(json "d['total']" <<<"$LIST")" = "200" ]
check "page size is respected"                [ "$(json "len(d['data'])" <<<"$LIST")" = "5" ]
APP_ID=$(json "d['data'][0]['id']" <<<"$LIST")
DETAIL=$(curl -fsS "$UI/api/applicants/$APP_ID")
check "details contain the 15 model inputs"   [ "$(json "len(d['features'])" <<<"$DETAIL")" = "15" ]
check "unknown applicant is 404"              [ "$(status "$API/api/applicants/999999")" = "404" ]

echo "== Research inference: submit inputs, save and read back the result"
check "predictions need login (401)"          [ "$(status -X POST "$API/api/predictions" -H "Content-Type: application/json" -d "{\"applicant_id\":$APP_ID}")" = "401" ]
PRED=$(curl -fsS -X POST "$UI/api/predictions" "${AUTH[@]}" -H "Content-Type: application/json" -d "{\"applicant_id\":$APP_ID}")
PRED_ID=$(json "d['id']" <<<"$PRED")
check "prediction is a probability in [0, 1]" python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert 0 <= d['probability'] <= 1" "$PRED"
check "label follows the tuned threshold"     python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert d['prediction'] == int(d['probability'] >= d['threshold'])" "$PRED"
FEATURES=$(python3 -c "import json,sys; print(json.dumps(json.loads(sys.argv[1])['features']))" "$DETAIL")
MANUAL=$(curl -fsS -X POST "$API/api/predictions" "${AUTH[@]}" -H "Content-Type: application/json" -d "{\"features\":$FEATURES}")
check "manual feature submission gives the same score" python3 -c "import json,sys; a=json.loads(sys.argv[1]); b=json.loads(sys.argv[2]); assert a['probability']==b['probability']" "$PRED" "$MANUAL"
check "invalid inputs are rejected (422)"     [ "$(status -X POST "$API/api/predictions" "${AUTH[@]}" -H "Content-Type: application/json" -d '{"features":{"EXT_SOURCE_2":0.5}}')" = "422" ]
check "saved result can be read back"         [ "$(curl -fsS "$API/api/predictions/$PRED_ID" "${AUTH[@]}" | json "d['id']")" = "$PRED_ID" ]
check "history lists both saved results"      [ "$(curl -fsS "$API/api/predictions" "${AUTH[@]}" | json "len(d['data'])")" = "2" ]

echo "== Logout"
check "logout revokes the token"              [ "$(status -X POST "$API/api/auth/logout" "${AUTH[@]}")" = "204" ]
check "revoked token is refused (401)"        [ "$(status "$API/api/auth/me" "${AUTH[@]}")" = "401" ]

echo "All $PASS end-to-end checks passed."
