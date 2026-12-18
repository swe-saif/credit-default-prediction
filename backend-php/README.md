# PHP backend (`backend-php/`)

The application API. The Angular app talks only to this service; this service calls the Python model service
(`ml-service/`) for predictions and stores users, the applicant catalog and saved predictions in SQLite.

## Run locally

```bash
cd backend-php
composer install
# the model service must be running for predictions: python ml-service/app.py
ML_SERVICE_URL=http://127.0.0.1:5000 php -S 127.0.0.1:8080 -t public public/index.php
```

On Windows PowerShell, set the variable first: `$env:ML_SERVICE_URL="http://127.0.0.1:5000"`.

## Checks (the same ones `backend-ci.yml` runs)

```bash
composer validate --strict
composer lint      # php -l on every file
composer analyse   # PHPStan, level 6
composer test      # PHPUnit (uses a fake model service, no Python needed)
```

## Endpoints

| Method | Path | Login | What it does |
|---|---|---|---|
| GET | `/api/health` | no | PHP status and whether the model service answers |
| POST | `/api/auth/register` | no | `{name, email, password}` → `{user, token}` |
| POST | `/api/auth/login` | no | `{email, password}` → `{user, token}` |
| GET | `/api/auth/me` | yes | the current user |
| POST | `/api/auth/logout` | yes | revokes the token |
| GET | `/api/features` | no | names of the 15 model inputs |
| GET | `/api/applicants?page=&per_page=` | no | applicant catalog (from `dataset/applicants_catalog.csv`) |
| GET | `/api/applicants/{id}` | no | one applicant with all 15 inputs and the true outcome |
| POST | `/api/predict` | no | score 15 inputs without saving |
| POST | `/api/predictions` | yes | score `{applicant_id}` or `{features}` and save the result |
| GET | `/api/predictions` | yes | the user's saved predictions |
| GET | `/api/predictions/{id}` | yes | one saved prediction (owner only) |

Send the token as `Authorization: Bearer <token>`.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ML_SERVICE_URL` | `http://127.0.0.1:5000` | base URL of the Python model service |
| `DB_PATH` | `var/app.sqlite` | SQLite file |
| `CATALOG_CSV` | `../dataset/applicants_catalog.csv` | applicants loaded into the catalog on first start |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:4200` | comma-separated frontend origins allowed to call the API |
| `TOKEN_TTL_SECONDS` | `86400` | how long a login token stays valid |
