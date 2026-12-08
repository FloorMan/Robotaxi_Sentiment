"""Author hashing. Usernames are hashed as soon as data is loaded and never written to processed/."""
import hashlib
import os

import pandas as pd

from .config import AUTHOR_SALT_ENV


def get_salt():
    salt = os.environ.get(AUTHOR_SALT_ENV)
    if not salt:
        raise RuntimeError(
            f"Set the {AUTHOR_SALT_ENV} env var (or add it to Research/.env) before loading data. "
            "Keep the same value across runs so author_hash stays stable.")
    return salt


def hash_one(name, salt=None):
    """Salted SHA-256 of one username, truncated to 16 hex chars (64 bits)."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None
    salt = salt or get_salt()
    return hashlib.sha256(f"{salt}:{name}".encode("utf-8")).hexdigest()[:16]


def hash_authors(authors):
    """Hash a Series of usernames. Repeated names are hashed once."""
    salt = get_salt()
    uniques = pd.unique(authors.dropna())
    lookup = {name: hash_one(name, salt) for name in uniques}
    return authors.map(lookup)
