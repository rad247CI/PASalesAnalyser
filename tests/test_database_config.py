from unittest.mock import Mock, patch

import pytest

from app.db import make_engine


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg2"])
def test_postgres_uses_installed_psycopg2_driver(scheme):
    url = f"{scheme}://user:password@localhost/example"
    fake_engine = Mock()
    with patch("app.db.create_engine", return_value=fake_engine) as create, \
            patch("app.db.metadata.create_all") as create_tables,             patch("app.db.upgrade_schema") as upgrade:
        assert make_engine(url) is fake_engine
    create.assert_called_once_with(
        "postgresql+psycopg2://user:password@localhost/example",
        pool_pre_ping=True, future=True,
    )
    create_tables.assert_called_once_with(fake_engine)
    upgrade.assert_called_once_with(fake_engine)
