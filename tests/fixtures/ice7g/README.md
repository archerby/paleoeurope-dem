# ICE-7G Fixture (Local Generation)

The open-demo GIA pipeline mirrors production by using two matrices per epoch:

- ICE-6G for bedrock (GIA) correction
- ICE-7G for ice thickness (`stgit`)

`ICE7G_fixture.nc` is **not redistributed** with this repository: the
ICE-7G_NA model files (Roy & Peltier) carry no redistribution licence.  Tests
that need it skip until you generate it locally from files downloaded from the
model authors.  The generated file is git-ignored; do not commit it.

## Generate

1. Place the ICE-7G per-epoch NetCDF files in the path configured in:
   `scripts/prepare_test_fixtures.py` (`ICE7G_DIR`).
2. Run:

```bash
python scripts/prepare_test_fixtures.py
```

Expected input filenames:

- `I7G_NA.VM7_1deg.0.nc`
- `I7G_NA.VM7_1deg.8.nc`
- `I7G_NA.VM7_1deg.12.nc`
- `I7G_NA.VM7_1deg.21.nc`

Output:

- `tests/fixtures/ice7g/ICE7G_fixture.nc`
