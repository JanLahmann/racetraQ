# racetraQ on a QuBins base image (core Qiskit + Aer + IBM Runtime, amd64 + arm64).
FROM ghcr.io/qubins-org/images:latest-small

# shadow-utils security update (CVE-2026-150246) the base predates
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends --only-upgrade passwd login.defs \
 && rm -rf /var/lib/apt/lists/*
USER 1000

COPY --chown=1000:100 . /opt/racetraq
# Floors at the fixed versions for packages Trivy has flagged in a superseded
# base layer (the image already has newer ones; see .trivyignore): keeps a
# real regression out.
RUN pip install --no-cache-dir --upgrade "msgpack>=1.2.3" "setuptools>=78.1.1" "urllib3>=2.8.0" \
 && pip install --no-cache-dir /opt/racetraq

EXPOSE 8000
CMD ["python", "-m", "racetraq", "--host", "0.0.0.0", "--port", "8000"]
