from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd

from cph200c.config import TABLES_DIR
from cph200c.logging_utils import configure_logger, logged_runtime


FDA_GUIDANCE_URL = "https://www.fda.gov/media/184856/download"
FDA_PRESS_URL = (
    "https://www.fda.gov/news-events/press-announcements/"
    "fda-issues-comprehensive-draft-guidance-developers-artificial-intelligence-enabled-medical-devices"
)

def main() -> None:
    logger = configure_logger("fda_notes")
    with logged_runtime(logger, "fda_notes"):
        sources = pd.DataFrame(
            [
                {
                    "source": "FDA draft guidance",
                    "date": "2025-01-07",
                    "url": FDA_GUIDANCE_URL,
                    "use": "Primary draft-guidance text",
                },
                {
                    "source": "FDA press announcement",
                    "date": "2025-01-06",
                    "url": FDA_PRESS_URL,
                    "use": "Comment deadline and FDA framing",
                },
            ]
        )
        source_path = TABLES_DIR / "fda_sources.csv"
        sources.to_csv(source_path, index=False)

        logger.info("wrote=%s", source_path)


if __name__ == "__main__":
    main()
