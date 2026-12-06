# make install | doctor | test | eval | eval-quick | guard-eval | scrub-logs | run | docker-build | docker-run | deploy-cloudrun
PY ?= python

install:
	$(PY) -m pip install -r requirements-lock.txt

doctor:
	$(PY) healthcheck.py

doctor-online:
	$(PY) healthcheck.py --online --service

test:
	DRY_RUN=true $(PY) -m pytest -q tests

eval:
	$(PY) run_eval.py

eval-quick:
	$(PY) run_eval.py --quick

guard-eval:
	DRY_RUN=true $(PY) guard_eval.py

scrub-logs:
	$(PY) debug/scrub_stored_logs.py --apply

run:
	streamlit run app.py

docker-build:
	docker build -t payledger-support:$$(cat VERSION) .

docker-run:
	docker run --rm -p 8501:8501 --env-file .env -v payledger-data:/data payledger-support:$$(cat VERSION)

deploy-cloudrun:
	bash deploy/cloud_run_deploy.sh   # needs PROJECT_ID=... and gcloud auth login
