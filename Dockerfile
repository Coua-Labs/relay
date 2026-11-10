FROM se315-pilot-deps:1
LABEL org.opencontainers.image.title="se315-pilot-worker"
COPY train.py prepare.py session.py worker.py checks.py integration.py benchmark.py reference_job.py /app/
CMD ["python", "checks.py", "--help"]
