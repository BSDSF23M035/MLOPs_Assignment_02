.PHONY: help up down logs ps ingest eval loadtest locust test lint smoke fault scale qdrant-cluster qdrant-demo matrix plot clean

help:
	@echo "RAGOps targets:"
	@echo "  make up        build and start the full stack (detached)"
	@echo "  make ingest    index the five policy PDFs"
	@echo "  make smoke     end-to-end smoke test"
	@echo "  make eval      run the 50-question evaluation (Ragas when LLM_API_KEY is set)"
	@echo "  make loadtest  headless Locust load test (10 users, 2 minutes)"
	@echo "  make scale     run the 1/2/4 replica retrieval experiment"
	@echo "  make fault     run the fault-injection suite"
	@echo "  make matrix    run the 1/2/4 replica x 1/10/25/50/100 user matrix"
	@echo "  make plot      render the load-test comparison charts"
	@echo "  make qdrant-demo  run the standalone 3-node replication demo"
	@echo "  make test      unit tests"
	@echo "  make lint      ruff"

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

ingest:
	python scripts/ingest.py

smoke:
	python scripts/smoke_test.py

eval:
	docker compose --profile eval run --rm evaluation

loadtest:
	docker compose --profile loadtest up locust

locust:
	docker compose run --rm -p 8089:8089 --entrypoint locust locust -f /mnt/locust/locustfile.py --host http://gateway:8000

test:
	pytest

lint:
	ruff check services scripts tests

fault:
	python scripts/fault_injection.py

scale:
	python scripts/scaling_demo.py --service retrieval --replicas 1 2 4 --restore

qdrant-cluster:
	docker compose -f docker-compose.yml -f infra/qdrant/cluster-compose.yml up -d qdrant qdrant-2 qdrant-3

qdrant-demo:
	python scripts/qdrant_cluster_demo.py

matrix:
	python scripts/loadtest_matrix.py

plot:
	python scripts/plot_loadtest.py

clean:
	docker compose down -v --remove-orphans
