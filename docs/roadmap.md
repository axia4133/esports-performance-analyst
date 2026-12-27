# Experiments and production roadmap

## Real-world modeling
V2 imports historical Oracle’s Elixir data, keeps identifiable players, and uses one Blue-side snapshot per game. Next: obtain broader permissioned seasons, include patch metadata and use rolling-origin validation. Compare per-role and per-patch slices; reserve a final future patch holdout. Compare calibration plots, bootstrapped confidence intervals with grouping by match, and stronger tree models. Track real Brier and AUC, class prevalence and feature drift across seasons; audit excluded games by league.

## Retrieval
The eight manually authored coaching notes are not current patch documentation. Expand with licensed sources and metadata, then use a human-authored held-out query set. Compare TF-IDF, dense, and hybrid retrieval using Recall@k and MRR. Measure latency and cost. Keep the test set frozen after choosing retrieval parameters.

## LoRA experiment (planned, not implemented or run)
Low-rank adaptation freezes an existing model's weights W and trains the small matrices A and B such that the adapted layer is W + (alpha/r) B A. Use it only if prompting and retrieval fail to achieve structured-answer reliability. Create de-identified prompt/evidence/answer triples, split by scenario/player before training, and exclude eval examples from training. Compare base and adapters of ranks 4 and 8 with the same rubric. Measure JSON validity, citation correctness, supported-claim precision, latency and cost, and track overfitting. Never use fine-tuning to memorize changing facts; retrieve those facts at runtime.

## Deployment and monitoring (planned)
Containerize and verify the existing Dockerfile, then use an AWS ECS/Fargate service behind authentication and a TLS load balancer. Store secrets in Secrets Manager, use PostgreSQL or read-only versioned snapshots instead of per-container SQLite for replicas, and grant least-privilege roles. CI should run tests on pull requests and build a tagged image on releases; require explicit promotion to staging/production. Track per-mode request count, latency p50/p95, 4xx/5xx, abstention, tool errors and cost. Compare incoming feature distributions against training data; wait for outcomes to calculate real Brier and AUC. Set alerts and a rollback procedure. No infrastructure has been provisioned.
