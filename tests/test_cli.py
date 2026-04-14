import logging

from boundary_layer_research.cli import _configure_library_logging


def test_configure_library_logging_suppresses_urllib3_debug_when_verbose():
    urllib_logger = logging.getLogger("urllib3")
    connectionpool_logger = logging.getLogger("urllib3.connectionpool")
    original_urllib_level = urllib_logger.level
    original_connectionpool_level = connectionpool_logger.level

    try:
        _configure_library_logging(verbose=True)

        assert urllib_logger.level == logging.INFO
        assert connectionpool_logger.level == logging.INFO
    finally:
        urllib_logger.setLevel(original_urllib_level)
        connectionpool_logger.setLevel(original_connectionpool_level)
