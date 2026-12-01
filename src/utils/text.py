"""Small text helpers shared by training and serving.

Lives under ``src/`` (stdlib only) so ``backend/`` can import it without pulling in
the training stack, and so the column names produced at ingestion and the alias
names accepted at serving come from one function rather than two copies.
"""

import re

_NON_WORD = re.compile(r"[^0-9a-zA-Z]+")


def slugify(name: str) -> str:
    """'sepal length (cm)' -> 'sepal_length_cm'; ' Flow Bytes/s' -> 'flow_bytes_s'."""
    return _NON_WORD.sub("_", str(name)).strip("_").lower()
