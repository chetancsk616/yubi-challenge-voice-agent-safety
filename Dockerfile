# Zero third-party dependencies: the only pin that matters is the interpreter image.
FROM python:3.11.9-slim
ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src
WORKDIR /app
COPY src ./src
COPY tests ./tests
# Default: run the full invariant suite, then the 100k-call audit benchmark (~1 minute).
CMD ["sh", "-c", "python -m unittest discover -s tests -t tests && python -m voiceaudit demo --n 100000 --out /tmp/out"]
