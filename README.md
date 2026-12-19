# Duplicated Borrowers, Inflated Results — Credit Default Prediction with a PHP + Angular + ML DevOps Stack

[![Backend CI (PHP)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/backend-ci.yml/badge.svg)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/backend-ci.yml)
[![Frontend CI (Angular)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/frontend-ci.yml)
[![ML Service CI](https://github.com/swe-saif/credit-default-prediction/actions/workflows/ml-service-ci.yml/badge.svg)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/ml-service-ci.yml)
[![Docker Compose Build](https://github.com/swe-saif/credit-default-prediction/actions/workflows/docker-build.yml/badge.svg)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/docker-build.yml)
[![Integration & E2E](https://github.com/swe-saif/credit-default-prediction/actions/workflows/integration-e2e.yml/badge.svg)](https://github.com/swe-saif/credit-default-prediction/actions/workflows/integration-e2e.yml)

**Author:** Saifullah (BSSE-F23-A, 232023) · DevOps Lab, BSSE Semester VII, Fall 2026
**Live deployment (AWS EC2):** `http://3.25.171.212` (UI) · `http://3.25.171.212:8080/api/health` (API)

---

## 1. Research contribution and dataset

**Title.** *Duplicated Borrowers, Inflated Results: Join Leakage, Model Capacity and Model Selection in Credit Default Prediction* — manuscript: [`paper/Journal_Manuscript.pdf`](paper/Journal_Manuscript.pdf).

**Baseline paper.** A. Febriyanti and T. R. Izzalqurny, "Predicting credit paying ability with machine learning algorithms," *Majalah Bisnis & IPTEK*, vol. 16, no. 1, 2023. It reported Random Forest and LightGBM as the best models on the Home Credit data.

**Problem.** Credit data are relational: one applicant has many Credit Bureau records. Joining `bureau.csv` to the applications row by row (1,509,345 rows) and then splitting the *rows* at random puts **93.4 %** of test rows next to a copy of the same applicant in the training set, so the models are tested on people they have already seen.

**Novel contribution (approved).**
- Measured this *join (group) leakage* with three protocols over five seeds: A = leaky row split, B = split by applicant, C = one row per applicant (bureau aggregated first), preprocessing fitted on training data only.
- Showed that the inflation grows with model capacity: Random Forest ROC-AUC falls from **0.994** (leaky) to **0.711** (honest), a gap of **0.283**, while logistic regression is unaffected (0.002). The leaky protocol **reverses the ranking** of the five models in every seed (Kendall τ = −0.60).
- Corrected result (Protocol C): **LightGBM ROC-AUC 0.765 ± 0.003** (PR-AUC 0.254), significantly better than XGBoost, Random Forest and logistic regression (DeLong test, Holm-corrected, 5/5 seeds).
- Deployed a compact 15-input LightGBM model (gender excluded) behind the web application in this repository.

**Dataset.** Home Credit Default Risk (Kaggle, 2018): 307,511 applicants × 122 columns, 1,716,428 bureau records, default rate 8.07 %. The full files exceed GitHub's limits, so [`dataset/`](dataset/) holds a documented, reproducible sample (5,000 applicants from the held-out test split + their 24,039 bureau records + a 200-applicant catalog used by the app), the [data dictionary](dataset/DATA_DICTIONARY.md) and the script that draws it ([`make_sample.py`](dataset/make_sample.py)).

**Research code.** `credit_risk/` (study: `python -m credit_risk.study`; results in `reports/study/`; guide in [`docs/STUDY.md`](docs/STUDY.md); literature in [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md)). A Colab version is in `colab/`.

## 2. Multi-technology architecture

```
                     ┌──────────────────────── Docker bridge network: credit-net ────────────────────────┐
 Browser ──HTTP:80──►│ frontend            /api/*  ►  backend-php            POST /predict  ►  ml-service   │
                     │ Angular + Nginx               PHP 8.3 + Apache (8080)                  Flask + gunicorn│
                     │ static UI, reverse proxy      users, tokens, catalog,                  LightGBM, 15   │
                     │                               saved predictions (SQLite)               inputs, :5000  │
                     └───────────────────────────────────────────────────────────────────────────────────┘
```

| Service | Folder | Technology | Responsibility |
|---|---|---|---|
| frontend | [`frontend/`](frontend/) | Angular 22, Nginx | UI; forwards `/api/*` to PHP |
| backend-php | [`backend-php/`](backend-php/) | PHP 8.3, Composer, PHPUnit, PHPStan, Apache | REST API: register/login (Bearer tokens), applicant catalog (list + details), predictions (calls ml-service, stores results), CORS |
| ml-service | [`ml-service/`](ml-service/) | Python 3.14, Flask, gunicorn, LightGBM | `/health`, `/predict`: validates inputs against the training schema, applies the tuned threshold |

PHP API endpoints are listed in [`backend-php/README.md`](backend-php/README.md). The browser never calls the model directly; only PHP does, over the internal network.

## 3. Run locally and with Docker Compose

**Docker Compose (recommended)** — needs Docker Desktop / Docker Engine with the Compose plugin:

```bash
cp .env.example .env            # PowerShell: Copy-Item .env.example .env ; edit ports/origins if needed
docker compose up -d --build    # builds and starts all three services
docker compose ps               # all three should be "healthy"
```

Open `http://localhost` (UI) and `http://localhost:8080/api/health` (API). Stop with `docker compose down` (add `-v` to delete the SQLite volume). All settings — image tag (`APP_VERSION=v1.0.0`), ports, service URLs, database path, model path, CORS origins — are documented in [`.env.example`](.env.example). Images are tagged `credit-default/<service>:v1.0.0` and `:latest`.

**Without Docker (development):**

```bash
pip install -r ml-service/requirements.txt && python ml-service/app.py                 # model on :5000
cd backend-php && composer install && ML_SERVICE_URL=http://127.0.0.1:5000 php -S 127.0.0.1:8080 -t public public/index.php
cd frontend && npm ci && npm start                                                     # UI on :4200
```

**Tests:** `composer test` / `composer analyse` (backend-php), `npm run lint && npm run typecheck && npx ng test --watch=false` (frontend), `python -m pytest` (ml-service), `bash tests/e2e/e2e.sh` (whole stack running).

## 4. Decoupled and combined CI/CD

| # | Workflow | Runs when | What it does |
|---|---|---|---|
| 1 | [`backend-ci.yml`](.github/workflows/backend-ci.yml) | `backend-php/**` changes | PHP 8.3, `composer install`, `php -l`, PHPStan, PHPUnit (17 tests), archives the build |
| 2 | [`frontend-ci.yml`](.github/workflows/frontend-ci.yml) | `frontend/**` changes | Node 22, `npm ci`, ESLint, TypeScript check, unit tests, production build artifact |
| — | [`ml-service-ci.yml`](.github/workflows/ml-service-ci.yml) | `ml-service/**`, `credit_risk/**` | pytest API tests for the research model |
| — | [`docker-build.yml`](.github/workflows/docker-build.yml) | Docker/service files | builds all images, `docker compose up --wait`, `docker compose ps`, smoke test |
| 3 | [`integration-e2e.yml`](.github/workflows/integration-e2e.yml) | every push / PR | starts **all** containers, runs 22 E2E assertions ([`tests/e2e/e2e.sh`](tests/e2e/e2e.sh)); the `deploy` job `needs: e2e`, so deployment to EC2 is blocked if any assertion fails |

Workflows 1 and 2 are path-filtered, so a backend failure is reported on its own and never runs or marks the frontend pipeline. Branching: `main` (release) ← `develop` (integration) ← `feature/*`, merged through pull requests.

Evidence (screenshots in [`docs/screenshots/`](docs/screenshots/)):

| Evidence | Screenshot |
|---|---|
| Backend CI green | ![backend-ci](docs/screenshots/backend-ci.png) |
| Frontend CI green | ![frontend-ci](docs/screenshots/frontend-ci.png) |
| Failure isolation (backend red, frontend not run) | ![isolation](docs/screenshots/failure-isolation.png) |
| Docker Compose build: `docker compose ps` | ![compose-ps](docs/screenshots/compose-ps.png) |
| Integration & E2E green (22 checks) | ![e2e](docs/screenshots/integration-e2e.png) |

To enable the automatic EC2 deployment job, add repository secrets `EC2_HOST`, `EC2_USER` (`ubuntu`) and `EC2_SSH_KEY` (contents of the `.pem` file). Without them the job passes the gate and reports that deployment was skipped.

## 5. AWS EC2 and Ansible proof of work

**Instance:** `credit-default` (i-0cb9bedddf1409e6a), region ap-southeast-2 (Sydney), public IP 3.25.171.212; Ubuntu Server 24.04 LTS, `t3.small` (2 vCPU, 2 GB RAM) + 2 GB swap, 20 GB gp3, key pair `credit-key`, Docker Engine + Compose plugin.

**Security group `credit-default-sg` (inbound):**

| Type | Port | Source | Why |
|---|---|---|---|
| SSH | 22 | administrator IP only | administration |
| HTTP | 80 | 0.0.0.0/0 | web UI (Nginx) |
| Custom TCP | 8080 | 0.0.0.0/0 | PHP REST API |

The model service (5000) is not published; it is reachable only inside the Docker network.

**Deploy:**

```bash
curl -fsSL https://get.docker.com | sudo sh
git clone https://github.com/swe-saif/credit-default-prediction.git && cd credit-default-prediction
cp .env.example .env     # set CORS_ALLOWED_ORIGINS=http://3.25.171.212,http://localhost
sudo docker compose up -d --build && sudo docker compose ps
```

| Evidence | Screenshot |
|---|---|
| EC2 instance details | ![ec2](docs/screenshots/ec2-instance.png) |
| Security group inbound rules | ![sg](docs/screenshots/security-group.png) |
| Live UI at the public IP with a prediction | ![live](docs/screenshots/live-ui.png) |
| Live API health at `:8080/api/health` | ![api](docs/screenshots/live-api.png) |

**Ansible** ([`ansible/`](ansible/)): [`inventory.ini`](ansible/inventory.ini) targets the three running containers through the `community.docker.docker` connection; [`install_monitoring.yml`](ansible/install_monitoring.yml) installs and verifies `htop` in every container in one run (apk on Alpine, apt on Debian) and is idempotent — the second run reports `changed=0`.

```bash
sudo apt-get install -y ansible
sudo ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml | tee ansible/run_output.txt
```

| Evidence | Screenshot |
|---|---|
| Playbook run (changed=1 per container) and re-run (changed=0) | ![ansible](docs/screenshots/ansible.png) |

Full terminal output of both runs on the EC2 host: [`ansible/run_output.txt`](ansible/run_output.txt) — first run `changed=1` on all three containers (htop 3.4.1 via apt on the Debian images, 3.3.0 via apk on Alpine Nginx), second run `changed=0`.

## 6. Research manuscript and citation

- Compiled manuscript (IEEE journal template, `IEEEtran`): [`paper/Journal_Manuscript.pdf`](paper/Journal_Manuscript.pdf)
- Overleaf-ready LaTeX source: [`paper/overleaf_ieee/`](paper/overleaf_ieee/) (`main.tex`, `references.bib`, `figures/`, `IEEEtran.cls`). Its section "System Architecture, DevOps Pipeline and Reproducibility" documents this deployment.
- A version in the baseline journal's format (*Majalah Bisnis & IPTEK*, APA style) is in [`paper/main_bistek.tex`](paper/main_bistek.tex).
- Target journal: IEEE-format journal submission; baseline journal: *Majalah Bisnis & IPTEK* (E-ISSN 2502-1559, P-ISSN 1410-6949, DOI prefix 10.55208/bistek).

**Cite this work:**

```bibtex
@misc{saifullah2026duplicated,
  author = {Saifullah},
  title  = {Duplicated Borrowers, Inflated Results: Join Leakage, Model Capacity and Model Selection in Credit Default Prediction},
  year   = {2026},
  note   = {Manuscript and code: https://github.com/swe-saif/credit-default-prediction}
}
```

## Repository layout

```
backend-php/          PHP API (Composer, PHPUnit, PHPStan, Dockerfile, .dockerignore)
ml-service/           Python/Flask model service (Dockerfile, .dockerignore, tests)
frontend/             Angular UI (Dockerfile, .dockerignore, Nginx template, ESLint, tests)
dataset/              data sample, data dictionary, sampling script
credit_risk/          research code (study, preprocessing, statistics)
ansible/              inventory.ini + install_monitoring.yml
tests/e2e/            end-to-end test script used by integration-e2e.yml
.github/workflows/    backend-ci, frontend-ci, ml-service-ci, docker-build, integration-e2e
paper/                LaTeX source + Journal_Manuscript.pdf
reports/              study results (JSON) and figures
compose.yaml          multi-container orchestration
.env.example          documented environment variables (no secrets)
```

The earlier lab README (Flask + GitHub Pages version) is kept in [`docs/LAB_README.md`](docs/LAB_README.md).
