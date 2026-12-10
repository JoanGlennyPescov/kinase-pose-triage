import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--structures",
        action="store",
        default=None,
        help="directory holding the reference PDB/mmCIF files, to recompute "
             "the measured values rather than only checking the table",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "structures: needs reference structures via --structures"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--structures"):
        return
    skip = pytest.mark.skip(reason="needs --structures /path/to/pdb_files")
    for item in items:
        if "structures" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def structures_dir(request):
    path = request.config.getoption("--structures")
    if path is None:
        pytest.skip("needs --structures")
    return path
