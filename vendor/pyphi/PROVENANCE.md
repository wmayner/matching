# PyPhi (pinned version for reproduction)

This is a pinned copy of PyPhi with local modifications to compute matching.

- Upstream: `git@github.com:wmayner/pyphi`
- Base commit: `78ff3934c711f40a9378270ad3cfc77f73085da0`
- Base branch: `feature/tpm-class`

The modifications relative to the base commit are recorded in
[`matching-pyphi-local-mods.patch`](./matching-pyphi-local-mods.patch) and touch:

- `pyphi/models/subsystem.py`
- `pyphi/network.py`
- `pyphi/relations.py`
- `pyphi/tpm.py`
- `pyphi/validate.py`
- `pyphi/visualize/distribution.py`
- `pyphi/visualize/phi_structure/__init__.py`
- `pyproject.toml`

## License

PyPhi is GPLv3 (see `LICENSE.md`); the modifications are under the same terms.
