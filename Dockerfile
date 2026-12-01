FROM se315-pilot-deps:1
LABEL org.opencontainers.image.title="se315-adaptive-worker"
COPY train.py prepare.py session.py worker.py checks.py integration.py benchmark.py reference_job.py scheduling.py adaptive.py adaptive_worker.py adaptive_checks.py adaptive_experiments.py input_bundle.py /app/
CMD ["python", "checks.py", "--help"]
