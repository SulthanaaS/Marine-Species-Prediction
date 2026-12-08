
import logging
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from src.utils.logger import get_logger
from src.utils.exceptions import DataIngestionError


class DataIngestion:

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def load_csv(self, file_path: str) -> pd.DataFrame:

        path = Path(file_path)

        try:
            # Check whether the file exists
            if not path.exists():
                raise DataIngestionError(
                    f"Dataset not found: {path}"
                )

            self.logger.info("Loading dataset from: %s", path)

            # Read CSV file
            df = pd.read_csv(path)

            # Check whether the dataset is empty
            if df.empty:
                raise DataIngestionError(
                    "The dataset is empty."
                )

            self.logger.info(
                "Dataset loaded successfully. Rows: %d, Columns: %d",
                df.shape[0],
                df.shape[1]
            )

            return df

        except DataIngestionError:
            self.logger.exception("Data ingestion failed.")
            raise

        except (EmptyDataError, ParserError, UnicodeDecodeError) as error:
            self.logger.exception("Unable to parse the CSV file.")
            raise DataIngestionError(
                f"Invalid or unreadable CSV file: {error}"
            ) from error

        except Exception as error:
            self.logger.exception("Unexpected error during data ingestion.")
            raise DataIngestionError(
                f"Unexpected data ingestion error: {error}"
            ) from error
