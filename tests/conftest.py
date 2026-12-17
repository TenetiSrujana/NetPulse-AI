"""Build the simulated data and the classifier once if they are missing (fresh clone)."""
from netpulse import config


def pytest_sessionstart(session):
    if not config.DB_PATH.exists() or not config.MODEL_PATH.exists():
        from netpulse import generate_data, pipeline
        generate_data.build()
        pipeline.run()
